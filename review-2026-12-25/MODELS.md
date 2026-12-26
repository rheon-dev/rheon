<!-- kind: record -->
# Review of 2026-12-25: the model families (`rheon` @ `0ab74ae5b`)

This document is the canonical model-families record for the two-pass adversarial audit of `rheon` at `origin/main` = `0ab74ae5b` (471 commits after `v2.2.0` `aa9b13d45`, 30 commits after `review-2026-12-23` baseline `bf979427b`). The executive summary and 85-finding master index are in [README.md](README.md); cross-cutting runtime, bank lifecycle, windowing, Polars/Python integration, and branch/mutation-ledger findings are in [CROSS-CUTTING.md](CROSS-CUTTING.md); executable verification scripts and verbatim outputs are in [VERIFICATION.md](VERIFICATION.md).

**Ground-truth hierarchy applied throughout:** Live execution on the prebuilt `0ab74ae5b` wheel (Pass 2 Shard N3) supersedes static Pass 2 (Gemini Neon Extra-High, Shards N1 & N2), which supersedes Pass 1 (Carbon-High, Shards 1, 2 & 4). Every finding below reflects post-execution severity, exact `v2.2.0` (`aa9b13d45`, annotated tag `e4c449e5c`) vs `0ab74ae5b` provenance, and zero double-counting against [CROSS-CUTTING.md](CROSS-CUTTING.md).

---

## Summary by model family area

| Area | Family scope | `MOD-*` IDs | Count | High | Medium | Low |
|---|---|---|---:|---:|---:|---:|
| [Solve family (SLV)](#area-slv) | `ewridge`, `rls`, `lasso`, `qp` | `MOD-01`..`MOD-04` | 4 | 3 | 0 | 1 |
| [Robust regression (ROB)](#area-rob) | `huber`, `quantile`, `expectile`, `SignedEwQuantile` | `MOD-05`..`MOD-06` | 2 | 1 | 1 | 0 |
| [Filters (FLT)](#area-flt) | `kalman` (linear, discount smoother, nonlinear), `holt` | `MOD-07`..`MOD-08` | 2 | 2 | 0 | 0 |
| [Generalized linear models and Tobit (GLX)](#area-glx) | `glm`, `tobit` | `MOD-09`..`MOD-10` | 2 | 0 | 2 | 0 |
| [Classification (CLS)](#area-cls) | `multinomial`, `ordinal`, `ew_class` | `MOD-11`..`MOD-12` | 2 | 1 | 1 | 0 |
| [Gradient, kernel, neighbour and bandit (GRA)](#area-gra) | `sgd`, `ftrl`, `fm`, `pa`, `krls`, `knn`, `bandit` | `MOD-13`..`MOD-17` | 5 | 1 | 2 | 2 |
| [Forests, trees, rules and ensembles (FRS)](#area-frs) | `hst`, `hoeffding_tree_*`, `hat`, `arf`, `amf`, `amrules`, `sgt`, `online_bagging_*`, `online_boosting_*` | `MOD-18`..`MOD-26` | 9 | 6 | 1 | 2 |
| [GARCH family, DCC, DECO and tails (GAR)](#area-gar) | `garch`, `dcc`, `deco`, `dist_fit`, `tails` | `MOD-27`..`MOD-29` | 3 | 1 | 2 | 0 |
| [High-frequency models (HFQ)](#area-hfq) | `realized`, `power_variation`, `rcov`, `hawkes`, `bars` | `MOD-30`..`MOD-32` | 3 | 0 | 3 | 0 |
| [Moments, covariance, PCA and dependence (MOM)](#area-mom) | `ewm_moments`, `ew_cov`, `pca`, `dependence`, `marginal` | `MOD-33` | 1 | 0 | 1 | 0 |
| [Time-series models (ARM)](#area-arm) | `ar`, `sarima`, `vector_ar`, `dynamic_factor`, `spectral` | `MOD-34`..`MOD-38` | 5 | 4 | 1 | 0 |
| [Change points, regimes and drift (CHG)](#area-chg) | `bocpd`, `breaks`, `corrchange`, `hmm`, `drift` | `MOD-39`..`MOD-45` | 7 | 2 | 3 | 2 |
| [Inference: SEs, intervals and calibration (INF)](#area-inf) | `sandwich`, `conformal`, `calibration`, `ClockHac` | `MOD-46` | 1 | 1 | 0 | 0 |
| [Sketches, isotonic and clustering (SKT)](#area-skt) | `tdigest`, `ddsketch`, `psquared`, `isotonic`, `gmm`, `kmeans` | `MOD-47`..`MOD-51` | 5 | 1 | 2 | 2 |
| **Total deduplicated model findings** | **All 14 model families** | **`MOD-01`..`MOD-51`** | **51** | **23** | **19** | **9** |

### Breakdown by Severity × Since, Origin Pass, and Verification Mode

| Severity | `In 2.2.0` | `After 2.2.0` | `Design on main (bf97942..0ab74ae5b)` | Total | Pass 1 Carbon-High | Pass 2 Neon-XHigh | `run (0ab74ae5b)` | `read (0ab74ae5b)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **High** | 14 | 8 | 1 | **23** | 17 | 6 | 21 | 2 |
| **Medium** | 14 | 3 | 2 | **19** | 16 | 3 | 4 | 15 |
| **Low** | 7 | 2 | 0 | **9** | 7 | 2 | 2 | 7 |
| **Total** | **35** | **13** | **3** | **51** | **40** | **11** | **27** | **24** |

> **Scope & deduplication boundary with [CROSS-CUTTING.md](CROSS-CUTTING.md):** Cross-cutting runtime/bank/eval/ledger defects (`C1-02` direct-API ring monotonicity, `C3-01`..`C3-17`, `C4-01` `PLAN 900–909` omission of `ROB-01`/`ROB-02`, `C4-04` `Stream::inflation_unjudged`, `C4-07` `Bars::finish`, `C4-08` `mutants-sweep` starvation, `C4-09`/`C4-10`, and `N2-01`..`N2-10`) live exclusively in [CROSS-CUTTING.md](CROSS-CUTTING.md). Six falsified model claims (`C1-08`, `C1-15`, `C2-16`, `C2-19`, `C2-26`, and live-falsified `N1-02`) are excluded from `MOD-01`..`MOD-51` and recorded in [Model claims falsified during Pass 2 and live execution](#falsified-model-claims).

---

## Master index of model findings (`MOD-01`..`MOD-51`)

| ID | Title | Family | Severity | Since | Origin Pass / IDs | Checked |
|---|---|---|---|---|---|---|
| [MOD-01](#mod-01) | `ewridge` dynamic-prior gate keys off static `prior_weight.is_some()`, breaking unready `prior_from` & `PLAN 888` | SLV | High | `In 2.2.0` | Pass 1 (`C1-01`, `C4-05`) | `run (0ab74ae5b)` |
| [MOD-02](#mod-02) | `Rls::gate_count` breaks feature-scale equivariance & `PLAN 901` unaged-Kish latch fails gaps/spikes/fast decay | SLV | High | `After 2.2.0` | Pass 1 (`C1-04`, `C2-14`, `C4-05`) | `run (0ab74ae5b)` |
| [MOD-03](#mod-03) | `Lasso` noise gate uses in-sample `sqrt(1 + df / n_kish)` and cold-starts at lightest penalty (`3.92 SE` at `n = p + 1`) | SLV | High | `In 2.2.0` | Pass 1 (`C1-06`) | `run (0ab74ae5b)` |
| [MOD-04](#mod-04) | `qp::solve_qp` false `Converged` at degenerate vertices & unscaled `g_i / a_i` dual check (`BLOCKED_AT_PUBLIC_API`) | SLV | Low | `In 2.2.0` | Pass 2 (`N1-10`) | `run (0ab74ae5b)` |
| [MOD-05](#mod-05) | `SignedEwQuantile` per-sign-half 6-octave folding collapses `centered_mad_scale` by `2,977x` (`huber_scale="mad"`) | ROB | High | `In 2.2.0` | Pass 1 (`C2-06`) | `run (0ab74ae5b)` |
| [MOD-06](#mod-06) | Committed `PLAN 889` `quantile` LS + marginal-residual warm-up causes `O(1)` heteroskedastic slope bias | ROB | Medium | `Design on main (bf97942..0ab74ae5b)` | Pass 1 (`C1-10`) | `read (0ab74ae5b)` |
| [MOD-07](#mod-07) | `Kalman` discount smoother (`q=None, smooth_se=False`) writes non-empty `Slot.kk` on cut, crashing `load_bytes()` | FLT | High | `In 2.2.0` | Pass 2 (`N1-01`) | `run (0ab74ae5b)` |
| [MOD-08](#mod-08) | `Kalman` nonlinear `iterated_step` traps `beta` past `|eta| > 30` and collapses `P` by `1.53e13x` in one row | FLT | High | `In 2.2.0` | Pass 2 (`N1-08`) | `run (0ab74ae5b)` |
| [MOD-09](#mod-09) | Raw `weight * weight` underflow in `tobit`/`multinomial`/`ordinal`/`sandwich` locks out legal aged weights | GLX | Medium | `In 2.2.0` | Pass 1 (`C1-05`) | `run (0ab74ae5b)` |
| [MOD-10](#mod-10) | `Glm` `label_clock` residual `PLAN 895` `se_eta` over-read & settlement-time `beta` scoring of dispersion/risk | GLX | Medium | `In 2.2.0` | Pass 1 (`C1-09`) | `read (0ab74ae5b)` |
| [MOD-11](#mod-11) | Committed `PLAN 904` `multinomial`/`ordinal` KL gate fails by `712x` on noisy logits, breaks `ordinal`, contradicts `§11a` | CLS | High | `Design on main (bf97942..0ab74ae5b)` | Pass 1 (`C1-03`, `C4-02`) | `run (0ab74ae5b)` |
| [MOD-12](#mod-12) | `Multinomial::renormalize` partial reset leaves stale state; `multinomial`/`ordinal`/`glm` `restore()` omits `.is_finite()` | CLS | Medium | `After 2.2.0` | Pass 1 (`C4-06`) | `read (0ab74ae5b)` |
| [MOD-13](#mod-13) | `KnnRegressor(aggregation="rbf")` divides `0.0 / 0.0 = NaN` on decayed legal weights & overflows `d * d` | GRA | High | `After 2.2.0` | Pass 1 (`C1-07`) | `run (0ab74ae5b)` |
| [MOD-14](#mod-14) | `Ftrl` (`loss="squared"`, decayed) skips `pending` decay on post-gap `y_spread == 0` return, resurrecting stale slopes | GRA | Medium | `In 2.2.0` | Pass 2 (`N1-11`) | `run (0ab74ae5b)` |
| [MOD-15](#mod-15) | `Sgd`/`Fm` divide all-row `w_sum` by per-target `unit_w` in `InvScaling` & mutate state on overflow; `Fm` unstandardized | GRA | Medium | `In 2.2.0` | Pass 1 (`C1-11`) | `read (0ab74ae5b)` |
| [MOD-16](#mod-16) | `Krls` frozen warmup scaler locks out ALD under unmonitored drift; non-clocked `Calibration` `LagRing` settlement order | GRA | Low | `In 2.2.0` | Pass 1 (`C1-14`) | `read (0ab74ae5b)` |
| [MOD-17](#mod-17) | `Bandit` (`scale_free`) unchecked `weight / age` `+inf` wipeout & `restore()` crash (`BLOCKED_AT_PUBLIC_API`) | GRA | Low | `After 2.2.0` | Pass 2 (`N1-06`) | `run (0ab74ae5b)` |
| [MOD-18](#mod-18) | `HalfSpaceTrees` `warm_buf` starvation near `max_state_bytes` degrades/inverts ROC-AUC (`0.9897 -> 0.8187`, `ENS-08`) | FRS | High | `In 2.2.0` | Pass 1 (`C2-01`) | `run (0ab74ae5b)` |
| [MOD-19](#mod-19) | `leaf_linear` (`HoeffdingTreeRegressor`/`AmRules` default `Adaptive` leaves) breaks weight invariance (`181.7x` MAE) | FRS | High | `In 2.2.0` | Pass 1 (`C2-10`) | `run (0ab74ae5b)` |
| [MOD-20](#mod-20) | `amf` weight-scale non-invariance (`59.9x` MAE at `w=1e-4`), drift inertia & pointer-chased layout (`FRS-06`, `AMF-01`) | FRS | High | `In 2.2.0` | Pass 1 (`C2-11`) | `run (0ab74ae5b)` |
| [MOD-21](#mod-21) | Missing `hold_row_age` (`PLAN 880` gap) under `label_clock` in `ensemble`/`PoolCalibrator`/`breaks` + unrefused `bocpd` | FRS | High | `After 2.2.0` | Pass 1 (`C2-12`) | `run (0ab74ae5b)` |
| [MOD-22](#mod-22) | `HoeffdingTreeRegressor` `kish_t2` + `TargetVar::add` yields `t^2 = +inf` and splits constant unit-weight `y === 0.3` | FRS | High | `After 2.2.0` | Pass 1 (`C4-03`) | `run (0ab74ae5b)` |
| [MOD-23](#mod-23) | `Sgt` inverts overflowed variance into `p_val = 0.0` (`1e90` splits) & breaks weight invariance (`1 -> 399` unique preds) | FRS | High | `In 2.2.0` | Pass 2 (`N1-09`) | `run (0ab74ae5b)` |
| [MOD-24](#mod-24) | Unweighted `Adwin` updates in `AmRules`/`Hat`/`Arf`/`ensemble` create `O(1)` drift-pruning discontinuity as `w -> 0+` | FRS | Medium | `In 2.2.0` | Pass 1 (`C2-24`) | `read (0ab74ae5b)` |
| [MOD-25](#mod-25) | `Sgt` silently drops positive subnormal weights `< f64::MIN_POSITIVE` | FRS | Low | `In 2.2.0` | Pass 1 (`C2-27`) | `read (0ab74ae5b)` |
| [MOD-26](#mod-26) | `_spec_ensemble.py` stale `1..256` `n_models` docstrings & `_spec.py` missing integer floor bounds (`PY-13`) | FRS | Low | `After 2.2.0` | Pass 1 (`C2-30`) | `read (0ab74ae5b)` |
| [MOD-27](#mod-27) | `deco(level="bounded")` pools raw `u_t = g_{n_t}(r_t)` across active-dimension changes, jumping `rho` (`0.500 -> 0.295`) | GAR | High | `In 2.2.0` | Pass 1 (`C2-08`) | `read (0ab74ae5b)` |
| [MOD-28](#mod-28) | `Garch` decayed `learn_as::<true>` evaluates unused `z^4`, silently dropping finite `dist="t"`/`"skewt"` shocks (`r=1e80`) | GAR | Medium | `After 2.2.0` | Pass 2 (`N1-12`) | `run (0ab74ae5b)` |
| [MOD-29](#mod-29) | Committed `PLAN 907` flaws: Gaussian QML sample kurtosis censors crashes/heavy tails; `gmm` interleaved split leaks AR(1) | GAR | Medium | `Design on main (bf97942..0ab74ae5b)` | Pass 1 (`C2-15`, `C1-10`) | `read (0ab74ae5b)` |
| [MOD-30](#mod-30) | `hawkes` marks (`m=1e-165`) bypass `WEIGHT_FLOOR` and lock out `0/200`, plus 4 raw-`w*w` siblings (`bocpd`/`sarima`/`garch`/`cal`) | HFQ | Medium | `In 2.2.0` | Pass 2 (`N1-04`) | `run (0ab74ae5b)` |
| [MOD-31](#mod-31) | `rcov(spot_bandwidth)` split-step lag-1 `lambda_2` breaks zero-weight invariance (Hard Rule 9) & treats `w > 0` as `1.0` | HFQ | Medium | `After 2.2.0` | Pass 1 (`C2-09`) | `read (0ab74ae5b)` |
| [MOD-32](#mod-32) | `realized` omits `NW/TW` factor on `tv`/`tq` (`-2/S` bias), mixes scaling in `bns`, understates decayed variance up to `2x` | HFQ | Medium | `In 2.2.0` | Pass 1 (`C2-18`) | `read (0ab74ae5b)` |
| [MOD-33](#mod-33) | Systemic raw `w * w` underflow across 9 models (`streampca`, `dcc`, `gmm`, `dependence`, `realized`, `pv`, `tdigest`, `ddsketch`, `pool_cal`) | MOM | Medium | `In 2.2.0` | Pass 1 (`C2-13`) | `read (0ab74ae5b)` |
| [MOD-34](#mod-34) | `dynamic_factor` `Stats::mstep` centered/uncentered mismatch attenuates loadings (`3.44x` worse MSE, `ARM-01`) + Heywood hijack | ARM | High | `After 2.2.0` | Pass 1 (`C2-02`) | `run (0ab74ae5b)` |
| [MOD-35](#mod-35) | `dynamic_factor` raw `E[Y^2] - E[Y]^2` cancellation permanently withholds `start` (`0/500` at `1e8` offset) or drops series | ARM | High | `After 2.2.0` | Pass 1 (`C2-03`) | `run (0ab74ae5b)` |
| [MOD-36](#mod-36) | `dynamic_factor` Kalman update ignores row `weight` (`w=1e-50` identical to `1.0`) + ~15 `Vec` heap allocs/row | ARM | High | `After 2.2.0` | Pass 1 (`C2-04`) | `run (0ab74ae5b)` |
| [MOD-37](#mod-37) | `Sarima` estimated-mode regressor uncentered `E[x^2] - E[x]^2` causes `1e9x` `se` blowup & `0/300` lockout | ARM | High | `In 2.2.0` | Pass 2 (`N1-05`) | `run (0ab74ae5b)` |
| [MOD-38](#mod-38) | `ar(spacing)`/`sarima` sub-slot ticks reset `self.pos` while pushing a full slot + direct `w=0` `NaN` hole injection | ARM | Medium | `In 2.2.0` | Pass 1 (`C2-17`) | `read (0ab74ae5b)` |
| [MOD-39](#mod-39) | `hmm` switching regression (`PLAN 806`): unshifted AR/`RSS` cancellation, intercept ridge, unscaled priors, `w -> 0+` jump | CHG | High | `After 2.2.0` | Pass 1 (`C2-05`) | `read (0ab74ae5b)` |
| [MOD-40](#mod-40) | `breaks/factor.rs` permanent first-row `w_ref` latch overflows `wn^5`, freezing HAC factor & flipping `cusum` sign | CHG | High | `In 2.2.0` | Pass 1 (`C2-07`) | `run (0ab74ae5b)` |
| [MOD-41](#mod-41) | `hmm` adds unscaled `transition_prior` directly to raw weighted transition counts, breaking weight invariance (`CHG-04`) | CHG | Medium | `In 2.2.0` | Pass 1 (`C2-22`) | `read (0ab74ae5b)` |
| [MOD-42](#mod-42) | `drift::PageHinkley` updates `mean` unweighted while scaling cumulative sum by `d_clock`, firing false post-gap alarms | CHG | Medium | `In 2.2.0` | Pass 1 (`C2-23`) | `read (0ab74ae5b)` |
| [MOD-43](#mod-43) | `breaks::TwinFit::wald` executes `~(32/3) k^3` dense Cholesky inversions and matmuls on every row (`SPD-03`) | CHG | Medium | `In 2.2.0` | Pass 1 (`C2-25`) | `read (0ab74ae5b)` |
| [MOD-44](#mod-44) | `bocpd` `map_run_length` truncation pile-up at `max_run_length` and bounded `log_evidence` drift | CHG | Low | `In 2.2.0` | Pass 1 (`C2-20`) | `read (0ab74ae5b)` |
| [MOD-45](#mod-45) | `corrchange(kind="window", n_perm > 0)` omits row weights from `self.ring`, ignoring weights in `permutation_crit` | CHG | Low | `In 2.2.0` | Pass 1 (`C2-21`) | `read (0ab74ae5b)` |
| [MOD-46](#mod-46) | `label_clock` `ClockHac`/`ClockKernel`/`ClockBuckets` stamp settlement/trigger time, inflating Wald by `1.580x` | INF | High | `In 2.2.0` | Pass 2 (`N1-03`) | `run (0ab74ae5b)` |
| [MOD-47](#mod-47) | `Isotonic` derives forward decay from summed `f64` clock `origin - own()`, freezing PAVA decay past `t = 1e17` | SKT | High | `In 2.2.0` | Pass 2 (`N1-07`) | `run (0ab74ae5b)` |
| [MOD-48](#mod-48) | Row-counted `window_rows` in `Knn`, `Isotonic`, `Expectile` ignore `label_clock` stamps, appending stale rows as newest | SKT | Medium | `In 2.2.0` | Pass 1 (`C1-12`) | `read (0ab74ae5b)` |
| [MOD-49](#mod-49) | `KnnCfg`/`IsotonicCfg::fixed_bytes` use `std::mem::size_of` in `restore()`; `Isotonic::from_merged` omits `fixed_bytes()` | SKT | Medium | `In 2.2.0` | Pass 1 (`C1-13`) | `read (0ab74ae5b)` |
| [MOD-50](#mod-50) | `psquared` repeated linear fallback bias on tied point masses and unweighted marker updates | SKT | Low | `In 2.2.0` | Pass 1 (`C2-28`) | `read (0ab74ae5b)` |
| [MOD-51](#mod-51) | `ddsketch_model` per-row multiplicative `s.decay(f)` causes subnormal bucket eviction under long short-`half_life` streams | SKT | Low | `In 2.2.0` | Pass 1 (`C2-29`) | `read (0ab74ae5b)` |

---

<a id="area-slv"></a>
## Solve family: `ewridge`, `rls`, `lasso`, and their solvers (SLV)

<a id="mod-01"></a>
### MOD-01: `ewridge` dynamic-prior gate and warm-up key off static `cfg.prior_weight.is_some()`, breaking unready `prior_from` / `coef_prior` and `PLAN 888`

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C1-01`, `C4-05` Part 2); refined in Pass 2 Neon-XHigh (N1) & resized in live run (N3).
- **Kind / Builder:** `rheon.spec.ewridge(..., prior_from=..., prior_weight=...)`, `rheon.spec.ewridge(..., coef_prior=..., prior_weight=...)`
- **Severity:** High
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/ewridge/inflation.rs:66,104`; elevated to the default hierarchical path by post-`bf97942` `PLAN 886` `4772369fc` and committed design `PLAN 888` `1cb6792a4`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/ewridge/warmup.rs:65-70, 188-203, 264`, `crates/rheon-core/src/ewridge/inflation.rs:65-71, 104-110, 141-188`, `crates/rheon-core/src/ewridge.rs:2410-2455`, `crates/rheon-polars/src/stream/prior.rs:163-225`, `crates/rheon-polars/src/stream.rs:4121-4126`, `crates/rheon-polars/src/bank/drain.rs:166`, `docs/records/PLAN.md:935, 937`
- **What happens:** When a child `ewridge` spec configures `prior_from` or `coef_prior` alongside `prior_weight`, `write_ready_coefs` writes `f64::NAN` whenever the parent is unready (e.g., below `min_weight`, below `min_settled_frac`, or withheld under `PLAN 888`'s proposed parent noise gate). `EwRidge::solve_combo` routes that child to `solve_standard_combo` — a plain **un-priored** regression. Yet `kish_floor_met` (`warmup.rs:65-70`) and `error_inflation` (`inflation.rs:104-110`) inspect **static** `self.cfg.prior_weight.is_some()` rather than whether the solved fit actually received a finite prior, switching the noise gate from out-of-sample `Bound` $\sqrt{1 + \text{edf}/(n - \text{edf} - 1)}$ to in-sample `InSample` $\sqrt{1 + \text{edf}/n}$ and bypassing `sig2_deflators`. Three secondary defects compound this under `PLAN 888`: (i) a zero-data child (`W_j = 0`) predicts from the parent prior while reporting `error_inflation = 1.0`, ignoring the parent's own estimation variance; (ii) `prior_weight -> 0+` creates a discontinuous formula cliff between `Bound` and `InSample`; and (iii) off-row `write_ready_coefs` callers (`bank/drain.rs:166`) have no feature row `x` to evaluate row-dependent parent gates (`InSample` / `kalman` `per_row`), while `solve_every` delays child re-solves across parent gate transitions.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, `k = 24` standard normal features, `ridge = 1e-4`, `half_life = inf`, unready parent with `min_weight = 100.0`, child `prior_weight = 10.0`, `min_weight = 1.0`, `max_rows_between_solves = 1` over 35 rows):
  - Solo `ewridge` without `prior_from`: `served = 0/35` (properly withheld because `n_kish <= 2 * 25 + 1 = 51`).
  - Child `ewridge` with unready parent: Pass 1's `n = 2` opening claim did **not** trigger at `ridge = 1e-4` (row 2 withheld with `above_max_error_inflation`), **but the child opened prematurely at row 25 (`n = k + 1 = 25`)**, serving `10/35` completely un-priored fits with reported `error_inflation_y` = **`7.96x`** on row 25 (`pred = 5.8473`, `reason = None`) and **`20.18x`** on row 26 (`pred = 0.2526`, `reason = None`), far exceeding the default `sqrt(2) = 1.414` ceiling. (Confirmed identically on `k = 20, ridge = 0.1` in `C3-04(b)`: `parent = 0/35`, `solo = 0/35`, `child = 14/35`.)
- **A better answer:** Track per-slot actual prior incorporation (`slot_has_prior: Vec<bool>`) inside `EwRidge`, reverting `kish_floor_met`, `sig2_deflators`, and `error_inflation` strictly to `Bound` whenever no finite prior entered the solve. For active priors, unify `Bound` continuously across `prior_weight ∈ [0, ∞)` by crediting effective prior weight in the denominator while propagating the parent's excess estimation variance $(I - S)^2 (\varepsilon_{\text{parent}}^2 - 1)$ into the child's gate, trigger an immediate child solve on parent readiness transitions, and gate off-row `write_ready_coefs` callers strictly on state-only readiness.

<a id="mod-02"></a>
### MOD-02: `Rls::gate_count` breaks feature-scale equivariance, and committed `PLAN 901` unaged-Kish latch fails post-gap amnesia, weight spikes, and fast decay

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C1-04`, `C2-14`, `C4-05` Part 1); confirmed in Pass 2 Neon-XHigh (N1) & reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.rls(...)`; design flaw also affects `rheon.spec.kalman(...)` (cross-referenced from [Filters](#area-flt)).
- **Severity:** High
- **Since:** `After 2.2.0` (`Rls::gate_count` added post-`v2.2.0` in `PLAN 792`; `PLAN 901` design committed on `main` in `594cfd717`/`d151dff3b`, `bf97942..0ab74ae5b`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/rls.rs:212-235, 1214-1265, 1322-1365`, `crates/rheon-core/src/kalman/gate.rs`, `docs/records/PLAN.md:948, 953`
- **What happens:** Two tightly linked gating defects affect `rls` (and `kalman` via `PLAN 901`):
  1. **Live feature-scale break in `Rls::gate_count()` (`rls.rs:1214-1265`):** `gate_count()` estimates effective degrees of freedom as $e = k_{\text{slopes}} \max(0, 1 - k_{\text{slopes}} \alpha / \|R\|_F^2) + \mathbf{1}_{\text{intercept}}$ where $\alpha = 1 / \delta$ is in raw units $1/[x]^2$. Rescaling all features down by $10^{-2}$ shrinks $\|x_t\|^2$ by $10^{-4}$ relative to $k \alpha$, collapsing estimated $e \to 0.01$ on a 50-feature model at `n = 2` rows and opening the default `sqrt(2)` noise gate immediately. Heterogeneous feature scales ($x_1 \sim 10^3$, $x_{2..50} \sim 10^{-3}$) let one coordinate dominate $\|R\|_F^2$, miscounting $e$ across the remaining 49 unsupported slopes.
  2. **Committed `PLAN 901` unaged latch (`n0 > 2e + 1` staying open until restart):** Replacing decayed Kish counts with an unaged permanent latch breaks four real regimes: (a) under `PLAN 906` (`SLV-01`, weak/scale-free `delta`), a fast-decay `rls` (`half_life = 3`, `k = 10`, steady-state $n_{\text{kish}}^* = 8.66 < p = 11$) is genuinely underdetermined forever yet latches permanently open at row 24; (b) a forward clock gap of 20 half-lives decays the Gram by $2^{-20}$ without triggering a restart, leaving `rls` wide open on 1 effective post-gap row (`6.5x` noise blow-up); (c) a mid-stream weight spike ($w_t = 10^5$) collapses true $n_{\text{kish}} \to 1$ while the latch stays open; and (d) sparse/late-activating features still sit at diffuse prior variance after earlier features open the latch, while `kalman`'s `emit_error_inflation` still reports `inf` on served fast-filter rows (`FLT-02`).
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, `k = 50` features, `fit_intercept = False`, `half_life = inf`, `delta = 1.0`, `10` rows of pure `N(0, 1)` noise):
  - `scale = 0.01`: row 2 emits **`pred = -0.001557`**, **`infl = 1.0024`**, **`served = 8/10`** (50-parameter fit served from `n = 2` rows!).
  - `scale = 1.0`: row 2 withheld, `infl = 6.8105`, `served = 0/10`.
  - `scale = 10.0`: row 2 withheld, `infl = 67.3398`, `served = 0/10`.
- **A better answer:** Compute `Rls::gate_count` coordinate-wise in feature-variance-scaled units $\sum_j (\|R_{\cdot,j}\|^2 - \alpha_j) / \|R_{\cdot,j}\|^2$ (paired with `PLAN 906` scale-free `delta`), and keep decayed Kish/predictive-leverage gating rather than an unaged permanent latch: for `rls`, enforce decayed `Bound` (with unreachable-gate notice when steady-state $n_{\text{kish}}^* < 2p + 1$); for `kalman`, gate on exact diffuse/predictive leverage $x_t^\top P_{t|t-1} x_t / R_t$ so cold starts, post-gap covariance inflation, sparse late features, and weight spikes are handled by one unified state-space criterion.

<a id="mod-03"></a>
### MOD-03: `Lasso` noise gate uses in-sample `sqrt(1 + df / n_kish)` and cold-starts at lightest penalty, serving `3.92 SE` noise at `n = p + 1`

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C1-06`); confirmed in Pass 2 Neon-XHigh (N1) & reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.lasso(...)`
- **Severity:** High
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/lasso.rs:1826`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/lasso.rs:41-56, 483, 1787-1820, 2747`
- **What happens:** While `EwRidge` and `Rls` use out-of-sample `InflationForm::Bound` $= \sqrt{1 + \text{edf} / (n_{\text{kish}} - \text{edf} - 1)}$ (which diverges at $n_{\text{kish}} \le \text{edf} + 1$ and requires $n_{\text{kish}} > 2\,\text{edf} + 1$ at `sqrt(2)`), `Lasso::error_inflation_into` (`lasso.rs:1816`) still computes in-sample optimism `(1.0 + df / n).sqrt()`. Compounding this, `sel_idx` initializes to `np - 1` (`lasso.rs:483`) — the **lightest** (near-OLS) penalty on the descending path. As soon as $n_{\text{kish}} = p + 1$ (one row past exact interpolation, where true out-of-sample inverse-Wishart variance is unbounded), $\sqrt{1 + p / (p + 1)} < \sqrt{2}$, passing the default noise gate and serving wild overfit predictions.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, `k = 20` i.i.d. `N(0, 1)` noise features, `y ~ N(0, 1)`, `penalties = [1.0, 1e-6]`, `half_life = inf`):
  - `pred_y__p0.000001` opens at **`first_served = row 21`** (`n = 21` for `p = 21` parameters!).
  - First 5 served predictions incur **`first5_RMSE = 3.92 SE`** (`max|pred| = 6.99`) against a nominal `1.414 SE` gate.
- **A better answer:** Switch `Lasso::error_inflation_into` to `InflationForm::Bound` (`if n > df + 1.0 { (1.0 + df / (n - df - 1.0)).sqrt() } else { f64::INFINITY }`, using ridge-shrunk $\text{df}$ when `l2 > 0`), and initialize cold-start `sel_idx` to `0` (heaviest / null-shrunk penalty) until out-of-sample `sel_err` evidence accumulates.

<a id="mod-04"></a>
### MOD-04: `qp::solve_qp` exits early with false `QpStatus::Converged` at degenerate vertices and applies unscaled dual tolerance `g_i / a_i` without Bland's rule (`BLOCKED_AT_PUBLIC_API`)

- **Pass attribution & IDs:** Found by Pass 2 Neon-XHigh (`N1-10`); resized to Low / internal defense-in-depth (`BLOCKED_AT_PUBLIC_API`) in live run (N3).
- **Kind / Builder:** Internal `rheon_core::qp::solve_qp` solver behind bounded/equality-constrained `rheon.spec.ewridge(...)`.
- **Severity:** Low (internal Rust defense-in-depth; masked on standard public Python streams by `EwRidge` standardization/conditioning)
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/qp.rs:900, 1092`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/qp.rs:938-1025, 1108-1122`
- **What happens:** Two internal active-set QP defects exist in `rheon_core::qp::solve_qp`:
  1. At `qp.rs:1108-1122`, when a recently dropped bound `b_idx` immediately re-blocks at `alpha == 0.0` with `|work.p[b_idx]| <= 1e-10 * x_scale` (possible on rank-deficient or ill-conditioned active blocks), the solver restores `b_idx` and executes `status = QpStatus::Converged; break;` without checking whether any other active variable `j != b_idx` still violates dual feasibility.
  2. At `qp.rs:985-1019` (`has_eq && n_eq_free == 0`), dual feasibility tests `mu_lo <= mu_hi + tol_dual` where `q = work.g[i] / work.a[i]` divides gradient rounding error by `a[i]` while `tol_dual = 1e-11 * g_scale` is **not** scaled by `1 / |a_i|` (breaking invariance to rescaling the equality constraint $(a, b) \mapsto (c a, c b)$), and tie-breaking ignores `bland` anti-cycling.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 1): on public `EwRidge` constrained streams, standardization and conditioning prevented silent wrong convergence (2D simplex `(1e-6, 1.0)` returned `coef = [0.0, 1.0]`, `solve_failures = 2`; 3D rank-deficient box QP returned `coef = [0.0, 0.0, 3.0496]` vs true `~[0, 0, 3]`), classifying this as `BLOCKED_AT_PUBLIC_API` while confirming the source defects at `qp.rs:985-1122`.
- **A better answer:** On a zero-step re-block (`qp.rs:1110-1122`), exclude `b_idx` for the current vertex pass and return `Converged` only if no other active bound violates dual feasibility; in the `has_eq && n_eq_free == 0` branch (`qp.rs:985-1019`), test dual residuals `g_i - mu * a_i` in gradient units against `tol_dual` and apply Bland's smallest-index tie-breaking.

---

<a id="area-rob"></a>
## Robust regression: `huber`, `quantile`, `expectile` (ROB)

> **Area cross-references:** Standing High findings `ROB-01` (`+16.3 SE` steady-state breach at `hl = 50`) and `ROB-02` (`+27.5 SE` warm-up breach on rows 80–159) were omitted from `PLAN 900–909` (tracked as [CC-31](CROSS-CUTTING.md#cc-31) and live re-verified in [Standing status](#standing-2026-12-23)). `PLAN 910` (`de7a0fc90`, `held_median.rs:486-515` `MAD == 0` fallback) is vindicated as an open narrow performance task (while Pass 1 `C1-08`'s claim of swapped `w_lt`/`w_le` 100% dead fast path was falsified; see [Falsified claims](#falsified-model-claims)). `Expectile` `window_rows` late-row ordering is in [MOD-48](#mod-48).

<a id="mod-05"></a>
### MOD-05: `SignedEwQuantile` per-sign-half 6-octave band folding collapses `centered_mad_scale` by `2,977x` on shifted distributions

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-06`); sharpened in Pass 2 Neon-XHigh (N2) & reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.huber(..., huber_scale="mad")` and internal `stats::SignedEwQuantile` consumers.
- **Severity:** High
- **Since:** `In 2.2.0` (untouched by post-`bf97942` commit `2202b42bd`, which only added `recentre_mad` walk instrumentation)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/stats/signed.rs:140-260, 621-656, 713-810`
- **What happens:** `SignedEwQuantile` maintains positive and negative magnitudes in two independent logarithmic histograms (`pos: Side32`, `neg: Side32`), and `Side32::kept` (`signed.rs:193-210`) centers each sign half's $\pm 6$-octave active band on **that sign half's own median** (`pos.at` or `neg.at`) rather than on the global median $m$ or global MAD scale. Whenever the minority sign half holds small values near zero alongside large-magnitude tail points (e.g., negative median at `-1e-5` alongside `-3000.0`, while the global median sits at `+1.0`), `Side32::fold_to` (`signed.rs:221-224`) folds all tail mass beyond `neg.at * 2^6` downward into the innermost upper bucket (`-6.4e-4`). That pulls extreme negative deviations right next to the global median (`|(-6.4e-4) - 1.0| = 1.00064`), collapsing `centered_mad_scale` by orders of magnitude and introducing severe arrival-order dependence even at unit weights with no decay (`lam = 1.0`).
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, `huber(fit_intercept=False, half_life=inf, huber_scale="mad", emit_huber_scale=True, huber_refit_rows=0)` on 100 unit-weight rows `[-1e-12]*5 + [-1e-5]*4 + [-3000.0]*8 + [1.0]*38 + [3001.0]*45` at `x = 0`):
  - Exact true `centered_mad_scale = 4447.81` (`MAD = 3000.0 / 0.67448975`).
  - Live `huber_scale_y` (forward arrival order): **`1.4941`** — a **`2,977x` collapse**!
  - Live `huber_scale_y` (reversed negative arrival order): **`17.3274`** (severe order dependence; direct `SignedEwQuantile` simulation in N2 showed `1.505` vs `4410.2`).
- **A better answer:** Couple each sign half's upper octave retention floor to the global scale $\max(|m|, \text{mad\_scale}) \cdot 2^{\text{band}}$ (or track signed deviations directly around a shifting global anchor $m$ rather than splitting at fixed `0.0`), so minority-sign tail observations are never folded below the global MAD distance.

<a id="mod-06"></a>
### MOD-06: Committed `PLAN 889` `quantile` warm-up design (LS + marginal residual quantile) introduces `O(1)` heteroskedastic slope bias and `QuantileDensity` contamination

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C1-10` Part 2); confirmed in Pass 2 Neon-XHigh (N1). *(Note: `C1-10` Part 1 on `PLAN 907` is merged into [MOD-29](#mod-29); `C1-10` Part 3 on `fix-main-1213` branch hygiene is tracked with `C4-09` as [CC-33](CROSS-CUTTING.md#cc-33).)*
- **Kind / Builder:** Committed design `PLAN 889` (`1cb6792a4`) targeting `rheon.spec.quantile(...)`.
- **Severity:** Medium
- **Since:** `Design on main (bf97942..0ab74ae5b)`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `docs/records/PLAN.md:938` (`PLAN 889`), `crates/rheon-core/src/sandwich.rs:1170-1205, 3555-3630` (`QuantileDensity`)
- **What happens:** `PLAN 889` proposes serving warm-up `quantile` predictions while `!warm_done` (`n_kish < 2 * k_total`) by adding an empirical marginal $\tau$-quantile of residuals to the initial least-squares fit. Under heteroskedastic conditional scale $y = x^\top \beta + (1 + \gamma^\top x)\varepsilon$, the true conditional $\tau$-quantile is $x^\top(\beta + \gamma F_\varepsilon^{-1}(\tau))$, whereas LS + marginal residual quantile estimates $x^\top \beta + \bar Q_\tau$ — an $O(\|\gamma\| |F_\varepsilon^{-1}(\tau)|)$ systematic slope bias served as `"ready"`, followed by a discontinuous prediction jump at the exact row `warm_done` flips. If `Sandwich::update_quantile_ready` (`sandwich.rs:1174`) marks those rows ready, their biased residuals violate $\mathbb{P}(e \le 0 \mid x) = \tau$ and contaminate `Sandwich` meat and `QuantileDensity` ($\hat{f}(0)$). Moreover, `PLAN 889` fixes neither `ROB-01` (steady-state post-warm-up OLS fallback) nor `ROB-02` (rows `2k..500` before `DEFAULT_REFIT_ROWS = 500`).
- **Evidence:** Analytical proof verified against `docs/records/PLAN.md:938` and `sandwich.rs:1170-1205` at `0ab74ae5b`; for `tau = 0.99`, $|F_\varepsilon^{-1}(0.99)| = 2.33$, making slope error $2.33 \|\gamma\|$ throughout warm-up.
- **A better answer:** Instead of serving an uncalibrated LS + constant-shift warm-up fit, run an early regularized quantile LP/IRLS warm-up refit (e.g., adaptive doubling schedule starting at `n_kish >= max(3 * k, 20 / min(tau, 1 - tau))`, solving `ROB-02` simultaneously) and keep `Sandwich::update_quantile_ready` closed until true quantile residuals are emitted.

---

<a id="area-flt"></a>
## Filters: `kalman` and `holt` (FLT)

> **Area cross-references:** `PLAN 901`'s unaged-Kish latch flaw on `kalman` (`C2-14`/`C4-05`) is consolidated in [MOD-02](#mod-02). Standing `FLT-01` (`holt` Poisson-clock runaway: live `75.80 SE` RMSE, `777.01 SE` max error) and `FLT-02` remain unfixed at `0ab74ae5b` (see [Standing status](#standing-2026-12-23)). Pass 1 `C2-16` on `holt`/`PLAN 904` was falsified (see [Falsified claims](#falsified-model-claims)).

<a id="mod-07"></a>
### MOD-07: `Kalman` discount smoother (`q = None`, `smooth_se = False`) writes non-empty `Slot.kk` on any smoother cut, crashing `ModelBank.load_bytes()`

- **Pass attribution & IDs:** Found by Pass 2 Neon-XHigh (`N1-01`); reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.kalman(..., smooth_lag=...)` / `smooth_span=...` (default `q = None`, `smooth_se = False`)
- **Severity:** High
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/kalman/smooth.rs:1086`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/kalman/smooth.rs:562-580, 1029-1056, 1383-1391`, `crates/rheon-core/src/kalman.rs:2392, 3295`
- **What happens:** In a discount Kalman filter (`q = None`, the default) with RTS smoothing enabled and default `smooth_se = False`, `smooth_observe_in` (`smooth.rs:1388`) populates `Pending.p` with the upper-triangular posterior covariance (`len == k(k+1)/2`) so `repair_discount_gain` has $P_n$ available on the next observation (`keep_p = self.se || self.cfg.q.is_none()`). While the normal `Some(mut g)` arm of `Smoother::link` (`smooth.rs:1039`) strips `pend.p` (`kk: if self.se { pend.p } else { vec![] }`), the **`None =>` arm** (`smooth.rs:1050-1056`) — taken whenever `pend.broken` is set by `s.cut(...)` (triggered by a standardize remap exceeding `REMAP_LIMIT = 1e20` at `kalman.rs:2392`, `size_again` on indefiniteness at `kalman.rs:3295`, or a Cholesky failure in `gain()`) — moves `pend.p` **verbatim** into `Slot.kk`. Because `Smoother::is_valid` (`smooth.rs:574`) requires `s.kk.len() == 0` on every committed slot whenever `!self.se`, saving and reloading the bank while that broken slot remains in `r.slots` permanently crashes `ModelBank.load()` with `StateError::Damaged`.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 1, `kalman("k", features=["x"], targets=["y"], clock="t", gap_cap=10.0, half_life=5.0, coef_half_life=5.0, smooth_lag=10)`):
  - Mild feature shift `[1.0]*5 + [2.0, 3.0, ...]`: `carries(i) == True`, no `s.cut`, `load_bytes` OK.
  - Scale jump `rng.standard_normal(20)` followed by `[1e20, -1e20, 1e20, 2e20, -2e20]` (`> REMAP_LIMIT = 1e20`, triggering `!carries(i) -> s.cut(None)`): **`ModelBank.load_bytes(b.save_bytes())` CRASHED** with `ValueError: state file: it is damaged: kalman: its saved smoother has the wrong shape`.
- **A better answer:** Match the `Some` arm inside `Smoother::link`'s `None =>` branch (`smooth.rs:1050-1056`): `kk: if self.se { pend.p } else { Vec::new() }`, and add a save/load round-trip test exercising `s.cut(None)` and `s.cut(Some(pi))` under `q = None, smooth_se = false`.

<a id="mod-08"></a>
### MOD-08: `Kalman` nonlinear `iterated_step` minimizes a clamped-link objective with an unclamped gradient, trapping `beta` past `|eta| > 30` and collapsing `P` by `1.53e13x` in one row

- **Pass attribution & IDs:** Found by Pass 2 Neon-XHigh (`N1-08`); reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.kalman(..., family="poisson" | "binomial" | "gamma" | "tweedie", filter="ekf" | "iekf")`
- **Severity:** High
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/kalman/nonlinear.rs:1481`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/kalman/nonlinear.rs:1491-1616`, `crates/rheon-core/src/family.rs:86, 513-522`
- **What happens:** In `Kalman::iterated_step`, the line-search objective `f_at(cand)` evaluates the deviance through the clamped inverse link `mean_with(clamp(eta + delta, -30, 30))`, which is **identically flat** outside `[-30, 30]`. Inside the same loop (`nonlinear.rs:1538-1551`), however, `grad` and `newton`/`fisher` are computed from unclamped smooth derivatives. Whenever the prior linear predictor lands past `ETA_CLIP = 30` (e.g., $\eta = 32$ from a covariate spike $x = 16, \beta = 2$) and an observation contradicts it ($y = 0$), the Poisson Newton step has magnitude $|\text{step}| = e^{30}/(1/v + e^{30}) < 1$, so $\eta + t \cdot \text{step} > 30$ for every backtracking $t \in (0, 1]$. Inside the flat deviance plateau, the prior penalty $\delta^2 / (2v)$ strictly increases for every $t > 0$, so backtracking rejects every trial and exits with `delta = 0.0` (zero movement of `beta`). Line `1615` then **unconditionally** executes `take_rank1_sym(&mut self.p[j], &self.gain, s)` using the clamped boundary's Fisher information $e^{30} \approx 1.07 \times 10^{13}$, collapsing posterior variance $z^\top P^+ z$ to $\approx e^{-30} \approx 9.36 \times 10^{-14}$ in one row and permanently freezing the filter at $\mu = e^{30}$. The identical trap affects Tweedie (`Log`, $\eta > 30 + 1/(2-p)$), Gamma (`Log`, $\eta > 30 + vw/\phi$), and Binomial (`Logit`, $|\eta| > 30 + v$ on both tails).
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 1, `kalman("k", features=["x"], targets=["y"], family="poisson", filter="ekf", fit_intercept=False)` trained on 25 rows of `(x = 1, y = 7.39)` then fed 20 rows of `(x = 16, y = 0)`):
  - Row 24 (`x = 1, y = 7.39`): `pred = 7.3187`, `coef = 1.990819898`, `se = 0.074736`.
  - Row 25 (`x = 16, y = 0`): **`pred = 1.0686e+13`**, **`coef = 1.990819898`** (frozen), **`se = 1.9132e-08`** (**`1.53e+13x` one-row variance collapse**).
  - Row 44 (after 20 consecutive `y = 0` observations): **`pred = 1.0686e+13`**, **`se = 4.2753e-09`**, total `coef` movement across all 20 contradicting rows = **`9.085e-11`**.
- **A better answer:** Evaluate `f_at` using the unclamped globally convex negative log-likelihood (e.g., $\log(1 + e^\eta) - y\eta$ for Binomial Logit, $e^\eta - y\eta$ in log-space or with initial boundary projection `delta_0 = eta.clamp(-30, 30) - eta` for Poisson/Gamma/Tweedie so steps cross back into the interior), and never apply a boundary Fisher rank-1 covariance collapse when `delta` was clamped or rejected on a flat plateau.

---

<a id="area-glx"></a>
## Generalized linear models and `tobit` (GLX)

> **Area cross-references:** `Glm::restore` missing `.is_finite()` validation on buffered `exposure`/`features`/`y`/`offset` is consolidated in [MOD-12](#mod-12). `LazyFrame` projection pushdown dropping `tobit(left_column, right_column)` (`C3-03`) is in [CC-18](CROSS-CUTTING.md#cc-18).

<a id="mod-09"></a>
### MOD-09: Raw `weight * weight` underflow in `Tobit`, `Multinomial`, `Ordinal`, and `Sandwich::Cover` locks out legal aged weights

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C1-05`); refined in Pass 2 Neon-XHigh (N1) & resized from High to Medium in live run (N3). *(Part of the systemic raw-`w * w` family alongside [MOD-30](#mod-30) and [MOD-33](#mod-33).)*
- **Kind / Builder:** `rheon.spec.tobit(...)`, `rheon.spec.multinomial(...)`, `rheon.spec.ordinal(...)`, and any linear/GLM spec with `emit_robust_se=True` (`Sandwich::Cover`).
- **Severity:** Medium (resized from High post-N3: `WEIGHT_FLOOR = 1e-100` and `INPUT_BOUND = 1e100` at `model.rs:894` block direct `w = 1e-160` and `w = 1e160` — eliminating the claimed `w >= 1e155` `ModelBank.load()` crash — yet raw `w * w` underflow still reproduces publicly via legal `w_own = 1e-100` + `label_clock` aging)
- **Since:** `In 2.2.0`
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/tobit.rs:1352, 1525-1531`, `crates/rheon-core/src/tobit/gate.rs:85`, `crates/rheon-core/src/multinomial.rs:1441, 1645`, `crates/rheon-core/src/multinomial/gate.rs:66`, `crates/rheon-core/src/ordinal.rs:1182, 1828, 2266`, `crates/rheon-core/src/sandwich.rs:947, 1463, 1506`
- **What happens:** While main `kish` accumulators in `Tobit`, `Multinomial`, and `Ordinal` use exponent-scaled `sqsum::Squares`, their internal noise/start-gate accumulators (`w2`, `exact_w2`, `class_w2`) and `Sandwich::Cover` (`all`, `ready`, `hc2`) square weights directly in raw `f64` (`weight * weight`). When a legal input weight at or near `WEIGHT_FLOOR = 1e-100` undergoes decay or `label_clock` aging (`w_aged <= 1e-162`, still well above `f64::MIN_POSITIVE = 2.23e-308`), `w_aged * w_aged` underflows to exact `0.0` while `w_target` and `Squares` `kish` remain healthy. `Tobit`'s `se_latent` (`tobit/gate.rs:85`) returns `None` and `Multinomial`/`Ordinal`'s `levels_placed` returns `false`, permanently withholding predictions and breaking weight-scale invariance.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2):
  - Direct `tobit`: `w = 1.0` and `w = 1e-100` both serve `190/200` (`skipped = 0`); `w = 1e-160` and `w = 1e160` are blocked upstream (`skipped = 200`).
  - **2-target `tobit` with legal `label_clock` aging** (`n_kish = 60` rows for `y1`, `age = 210` half-lives, `skipped = 0`):
    - `w_own = 1.0`: **`pred_y1 = 1.5360`** (served).
    - `w_own = 1e-100` (`== WEIGHT_FLOOR`): **`pred_y1 = None`** (`withheld_reason = "above_max_error_inflation"`, `skipped = 0`) — permanent weight-scale lockout!
- **A better answer:** Unify all `w2`, `exact_w2`, `class_w2`, and `Sandwich::Cover` squared-weight accumulators (together with [MOD-30](#mod-30) and [MOD-33](#mod-33)) onto `sqsum::Squares` (exponent-rescaled `(mantissa, exp2)`), ensuring bit-exact invariance under $w_t \mapsto c w_t$ across the entire normal `f64` range.

<a id="mod-10"></a>
### MOD-10: `Glm` delayed-label (`label_clock`) defects: residual `PLAN 895` `se_eta` over-read and settlement-time `beta` scoring of `age_dispersion` / `age_risk`

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C1-09`); refined in Pass 2 Neon-XHigh (N1).
- **Kind / Builder:** `rheon.spec.glm(..., clock=..., label_clock=..., emit_pred_std=True)`
- **Severity:** Medium
- **Since:** `In 2.2.0` (settlement-time scoring present in `2.2.0`; `PLAN 895` residual over-read persists after post-`bf97942` `PLAN 885` commit `729bf4e21`)
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/glm.rs:1844-1869, 2989, 3212-3320, 4580-4626`, `docs/records/PLAN.md:934, 944`
- **What happens:** Two distinct `label_clock` defects remain in `Glm` after `PLAN 885` (`729bf4e21`):
  1. **Root cause of open `PLAN 895` (`se_eta` $1.25\times$–$3\times$ over-read under variable label delays):** When a fraction $1 - \pi$ of recent exponentially weighted rows are still in flight, accumulated Fisher information $G_T$ is thinned by $\pi$. Online post-refit `Glm::learn` preconditions steps by $(G_{\text{before}} + P)^{-1}$ (damping step variance more strongly when $G_{\text{before}}$ is thinned) without subtracting a ridge score $-P\beta$, yet `read_of` (`glm.rs:1862`) adds `(1.0 - rho) * sum_k P_k * a_k^2` to `s2`, treating un-thinned penalty $P$ as an additive variance source rather than a step damper and inflating `se_eta` by up to $\sqrt{1 + P / (\pi G)}$.
  2. **Settlement-time `beta` scoring (`glm.rs:2989, 4590, 4626`):** When a delayed row predicted at origin $t_i$ settles at $T_{\text{settle}} > t_i$, `Glm` updates `age_risk` (`A0, A1, A2` for logistic/binomial Empirical-Bayes gating) and `age_dispersion` ($\hat{\phi}$ for Gaussian/Gamma/InverseGaussian/Tweedie `se_eta`) using `eta` recomputed from `self.beta[j]` at $T_{\text{settle}}$ rather than the causal prediction emitted at $t_i$, inflating $\hat{\phi}$ under parameter drift or shrinking it in-sample.
- **Evidence:** Source verification of `glm.rs:1844-1869, 2989, 4580-4626` at `0ab74ae5b`, matching the open `1.25x–3x` over-read documented in `docs/records/PLAN.md:944` (`PLAN 895`).
- **A better answer:** Remove the spurious `(1.0 - rho) * a' P a` variance inflation term in `read_of` for online post-refit steps (tracking realized quadratic step weight against thinned Fisher information), and pass causal `served_pred` via `score_served_next` (as `Lasso` does at `stream.rs:4316`) so `age_dispersion` and `age_risk` score the forecast actually emitted at $t_i$.

---

<a id="area-cls"></a>
## Classification: `multinomial`, `ordinal`, `ew_class` (CLS)

> **Area cross-references:** `multinomial`/`ordinal` raw `w * w` underflow is in [MOD-09](#mod-09). `LazyFrame` projection pushdown dropping `multinomial(offset=[...])` (`C3-03`) and `ew_class` late-row drop under `Snapshots::absorb_late` (`N2-02`) are in [CC-18](CROSS-CUTTING.md#cc-18) and [CC-11](CROSS-CUTTING.md#cc-11).

<a id="mod-11"></a>
### MOD-11: Committed `PLAN 904` `multinomial` / `ordinal` start gate (`tr(V(diag p - pp')) / 2 <= max_se^2 / 8, no state`) fails by `712x` on noisy logits, uses the wrong Fisher matrix for `ordinal`, and contradicts `PLAN.md §11a`

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C1-03`, `C4-02`); confirmed in Pass 2 Neon-XHigh (N1, N2) & numerically reproduced in live run (N3).
- **Kind / Builder:** Committed design `PLAN 904` (`594cfd717`, `d151dff3b`) targeting `rheon.spec.multinomial(...)` and `rheon.spec.ordinal(...)` (addressing `CLS-01` / `CLS-04`).
- **Severity:** High
- **Since:** `Design on main (bf97942..0ab74ae5b)`
- **Checked:** `run (0ab74ae5b)`
- **Where:** `docs/records/PLAN.md:674-680` (`§11a` / `PLAN 864`), `docs/records/PLAN.md:951` (`PLAN 904`), `crates/rheon-core/src/glm/risk.rs:17-60`, `crates/rheon-core/src/multinomial.rs:1635-1657`, `crates/rheon-core/src/ordinal.rs:1158-1255`
- **What happens:** Committed design `PLAN 904` (`blocks 2.3.0`) specifies gating `multinomial` and `ordinal` on the local 2nd-order Taylor trace $\frac{1}{2}\operatorname{tr}(V(\operatorname{diag}\hat{p} - \hat{p}\hat{p}^\top)) \le \text{max\_se}^2 / 8$ with `"no state"`. This fails on four independent grounds:
  1. **Unshrunk extreme-logit curvature collapse:** When a noisy early logit lands at $\hat\eta = 10$ with huge uncertainty $s_\eta = 8$ ($V = 64$), $\hat p(1 - \hat p) \approx e^{-10} = 4.54 \times 10^{-5}$ kills the Taylor trace even though true expected excess KL exceeds `1.0` nat. This directly contradicts binding decision `PLAN.md §11a` (`PLAN 864`, merged 24 hours earlier in `a59966428`), which already rejected unshrunk expected-excess-log-loss gating after measuring `2.6` to `4.4` nats of excess loss!
  2. **Lognormal rare-class tail blowup:** When a rare class has $\hat p_c = 10^{-3}$ ($\hat\eta_c = -6.9$) and large variance $V_{cc} = 25$ ($s_c = 5$), $\mathbb{E}[e^{Z_c}] = e^{\hat\eta_c + V_{cc}/2}$ grows exponentially while the local Taylor term $\frac{1}{2}\hat p_c V_{cc}$ stays tiny, understating true expected KL by `45x`.
  3. **Wrong Fisher matrix for cumulative `ordinal`:** $\operatorname{diag}(p) - pp^\top$ is the Hessian of canonical softmax only. Cumulative `ordinal` (`logit`, `probit`, `cloglog`) maps gap-parameterized cutpoints and slopes $\gamma = (\theta_0, d_1, \dots, d_{C-2}, \beta)$ to $p_c = F(\alpha_c - \eta) - F(\alpha_{c-1} - \eta)$, whose Fisher information is $J(\gamma)^\top \operatorname{diag}(p)^{-1} J(\gamma)$ (involving link densities $f$, not $p_c(1 - p_c)$).
  4. **Class-count $C$ scaling & binary cut mismatch:** At $C = 2, p = 0.5, \text{max\_se} = 1$, exact Gauss-Hermite risk in `glm/risk.rs:58` is `0.0937` nats vs `0.125` (+33% looser), while balanced $C$-class traces grow as $(C - 1) / (2C)$ (or linearly with $C$ across weak contrasts).
- **Evidence:** Live quadrature / Monte Carlo verification at `0ab74ae5b` (Shard N3 Script 2, `max_se = 1.0`, threshold `cut = 0.125` nats):
  - **Case 1 (noisy binary logit $\hat\eta = 10, s_\eta = 8$):** `Taylor = 0.00145 << 0.125` (PASSES) vs **`true E[KL] = 1.034` nats (`712x` off!)**.
  - **Case 2 (3-class rare class $\hat p = 10^{-3}, s_1 = 5$):** `Taylor = 0.01256 << 0.125` (PASSES) vs **`true E[KL] = 0.562` nats (`45x` off!)**.
  - **Case 3 (3-class probit `ordinal` at cutpoints `[-0.5, 0.5], eta = 0`):** exact Fisher info w.r.t. $\eta$ = **`0.8035`** vs softmax $p_0(1 - p_0) =$ **`0.2133`** (`3.77x` off).
- **A better answer:** Shrink $\hat\eta$ toward the already-tracked running class-frequency log-odds prior $\eta^{(0)}$ via empirical-Bayes factor $\kappa = \|\hat\eta - \eta^{(0)}\|^2 / (\|\hat\eta - \eta^{(0)}\|^2 + \operatorname{tr}(V))$ (zero new persistent arrays) and require upper-quantile certainty (a logit-variance cap or non-local Gauss-Hermite / log-partition upper bound) before evaluating KL risk; for `ordinal`, evaluate the gate in cumulative-link threshold coordinates $z_c = \alpha_c - x^\top\beta$ using the exact link Jacobian $J(\gamma)^\top \operatorname{diag}(p)^{-1} J(\gamma)$ and 1D quadrature.

<a id="mod-12"></a>
### MOD-12: `Multinomial::renormalize` performs a partial reset leaving stale state, and `multinomial` / `ordinal` / `glm` `restore()` omits `.is_finite()` validation on buffered rows

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C4-06`, surfaced via `origin/mutants-sweep:sweep/never3.txt`); confirmed in Pass 2 Neon-XHigh (N1, N2).
- **Kind / Builder:** `rheon.spec.multinomial(...)`, `rheon.spec.ordinal(...)`, `rheon.spec.glm(...)`
- **Severity:** Medium
- **Since:** `After 2.2.0` (`multinomial/start.rs::renormalize` and updated `check_restored` paths introduced post-`v2.2.0`)
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/multinomial/start.rs:518-547`, `crates/rheon-core/src/multinomial.rs:1335-1391`, `crates/rheon-core/src/ordinal.rs:1811-1895`, `crates/rheon-core/src/glm.rs:5004, 5115-5123`
- **What happens:** Two state-consistency & deserialization-validation defects were uncovered in untested `never3.txt` clusters:
  1. **Partial reset in `Multinomial::renormalize` (`multinomial/start.rs:540-546`):** When `Multinomial` has installed an early batch fit (`start.installed = true, start.done = false`) and receives null-target rows (`y = None, weight > 0`) spanning `> 1,000` half-lives, `renormalize()` drains all expired rows from `self.start.rows` and resets only `self.start = Start::new()` — unlike `Ordinal::renormalize` (`ordinal.rs:1837`), which calls `self.restart()`. Stale `params`, `step_at`, `mean`, `spread`, `own_size`, and `pull` survive into the next teaching cycle.
  2. **Missing `.is_finite()` checks in `restore()` (`STATE-3` / Hard Rule 5 tier (a)):** In `Multinomial::check_restored` (`multinomial.rs:1372, 1384-1386`) and `Ordinal::check_restored` (`ordinal.rs:1872, 1886-1889`), buffered row decay `r[wd - 1]` and `s.decay_tried` / `s.decay_mid` reject only `<= 0.0` / `NaN`, accepting `+f64::INFINITY` (turning `now / r[wd - 1]` into `0.0`). In `Glm::restore` (`glm.rs:5115-5123`), buffered refit rows check `exposure > 0.0` without `.is_finite()` and never verify `.is_finite()` on buffered `features`, `y`, or `offset`.
- **Evidence:** Direct source audit of `multinomial/start.rs:518-547`, `multinomial.rs:1335-1391`, `ordinal.rs:1811-1895`, and `glm.rs:5115-5123` at `0ab74ae5b` (all in `sweep/never3.txt` zero-coverage functions: 91 untested mutants in `Multinomial::check_restored`, 55 in `Glm::restore`).
- **A better answer:** Call `self.restart()` inside `Multinomial::renormalize` when `self.start.rows.is_empty()` (matching `Ordinal::renormalize`), enforce `.is_finite()` on all restored decay products (`r[wd - 1]`, `decay_tried`, `decay_mid`) in `Multinomial`/`Ordinal`, and validate `.is_finite()` across every column of `Glm` buffered refit rows (`features`, `y`, `offset`, `exposure`).

---

<a id="area-gra"></a>
## Gradient, kernel, neighbour, and bandit models (GRA)

> **Area cross-references:** `Knn` `window_rows` late-row ordering and `KnnCfg::fixed_bytes` `size_of` hazards are consolidated alongside `Isotonic` in [MOD-48](#mod-48) and [MOD-49](#mod-49). Standing `GRA-01` / `GRA-02` (`sgd` rare logistic bias and `65.82 SE` sign-loss scale failure) remain unfixed at `0ab74ae5b` (see [Standing status](#standing-2026-12-23)).

<a id="mod-13"></a>
### MOD-13: `KnnRegressor(aggregation="rbf")` divides `0.0 * mean / 0.0 = NaN` at default `smoothing = 0.0` on decayed legal weights and overflows `d * d` in `rbf::Work::interpolate`

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C1-07`); refined in Pass 2 Neon-XHigh (N1, clearing `KnnWindow::scale` sub-claim) & reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.knn_regressor(..., aggregation="rbf")`
- **Severity:** High
- **Since:** `After 2.2.0` (`crates/rheon-core/src/knn.rs` absent in `v2.2.0`; introduced post-2.2.0 with `PLAN 743`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/knn/regressor.rs:196-205`, `crates/rheon-core/src/knn/window.rs:627, 670-678`, `crates/rheon-core/src/knn/rbf.rs:283-315, 367-376`, `crates/rheon-core/src/knn.rs:58-59`
- **What happens:** `KnnWindow::search` (`window.rs:627`) admits any window neighbor with `ring.w[i] >= f64::MIN_POSITIVE`, then `neighbor_weights` (`window.rs:674-676`) divides every neighbor's weight by `top = max_i ring.w[i]`. When one retained neighbor's weight decays far below `top` (so `s.a[q] = ring.w[q] / top` underflows to `0.0`), `KnnRegressor::rbf` (`regressor.rs:198-199`) evaluates `rbf.smoothing * mean / s.a[q]`. At the **default `rbf_smoothing = 0.0`**, `0.0 * mean / 0.0` evaluates to **`f64::NAN`**, writing `NaN` onto the RBF LHS diagonal and aborting the solve with `Reason::NotIdentified` — directly violating `knn.rs:58-59` (*"at `smoothing = 0` the interpolant passes through every neighbor and the weights do not enter"*). At `rbf_smoothing > 0.0`, `pos / 0.0 = +inf` likewise aborts the entire fit instead of dropping the zero-weight neighbor. Separately, unlike `KnnWindow::search`, `rbf::Work::interpolate` (`rbf.rs:294-301`) accumulates raw `d2 += d * d` without a `hypot` overflow fallback, turning large query distances (`> 1.34e154`) into `0.0 * (-inf) = NaN`.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, `knn_regressor("k", targets=["y"], features=["x"], clock="t", gap_cap=1000.0, half_life=1.0, weight="w", n_neighbors=3, window_rows=10, aggregation="rbf", kernel="thin_plate_spline")`):
  - Naive `w = [1e-160, 1e160, ...]` is blocked upstream (`rows_skipped = 4`).
  - **Legal weights `w = [1e-100, 1e100, 1e100, 1e100, 1.0]` over `dt = 450.0` (`rows_skipped = 0`)**:
    - Unit weights: row 4 emits **`pred_y = 0.3915`** (`withheld_reason = None`).
    - Decayed legal weights: row 4 emits **`pred_y = None`** (**`withheld_reason = "not_identified"`**, `skipped = 0`).
- **A better answer:** Return `0.0` unconditionally inside `KnnRegressor::rbf` when `rbf.smoothing == 0.0` without dividing by `s.a[q]`; when `rbf.smoothing > 0.0`, filter out `s.a[q] == 0.0` neighbors before calling `rbf.work.solve`; and add the same `!d2.is_finite()` scaled `hypot` fallback to `rbf::Work::interpolate` that `KnnWindow::search` already uses.

<a id="mod-14"></a>
### MOD-14: `Ftrl` (`loss="squared"`, decayed) skips owed `pending` decay on post-gap `y_spread == 0` early return, resurrecting stale pre-gap slopes

- **Pass attribution & IDs:** Found by Pass 2 Neon-XHigh (`N1-11`); reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.ftrl(..., loss="squared", half_life=...)` (defaults `standardize=True, fit_intercept=True`)
- **Severity:** Medium
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/ftrl.rs:614-660`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/ftrl.rs:675-715, 1485-1565`
- **What happens:** Under default decayed squared-loss FTRL, lazy decay accumulates in `self.pending[j]` and is applied inside `teach()`. After a clock gap long enough to forget pre-gap history, the first post-gap row resets `y_spread[j] = [y_1, 0.0]` (`sy_new = 0.0`) and returns early at `ftrl.rs:707-713` **before** flushing `self.pending[j]` onto `(n, zz, prox)` and **before** zeroing `self.coef[j]`. On post-gap row 2 (`sy_new > 0.0`), `teach()` flushes `n, zz -> 0` yet executes the FTRL proximal step $z_2 = g_2 - (\sqrt{n_2}/\alpha)\, w_{\text{pre-gap}}$ using the **un-reset pre-gap `self.coef[j]`**. On post-gap row 3, that phantom proximal bias resurrects the forgotten pre-gap slope directly into `pred = my + sy * (z · coef)`.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 1, decayed squared FTRL `half_life = 1.0`, trained 200 rows on `y = +10 * x`, jumped `+2000` half-lives, then fed `y = -10 * x`):
  - Post-gap row 3: **`gap_pred = 14.4783`** vs fresh post-gap FTRL **`fresh_pred = 1.0106`** (**`diff = +13.4677`** — strong positive pre-gap slope resurrected after a 2000-half-life forgetting gap!).
- **A better answer:** Flush `self.pending[j]` onto `(n, zz, prox)` and recompute/zero `self.coef[j]` whenever `(n, zz)` decay to zero **before** taking the `if !(sy_new > 0.0 && sy_new.is_finite())` early return at `ftrl.rs:707`.

<a id="mod-15"></a>
### MOD-15: `Sgd` and `Fm` divide all-row `w_sum` by per-target `unit_w` in `InvScaling` and mutate state on overflow-refused steps; `Fm` lacks standardization

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C1-11`); confirmed in Pass 2 Neon-XHigh (N1).
- **Kind / Builder:** `rheon.spec.sgd(..., schedule="inv_scaling")`, `rheon.spec.fm(...)`
- **Severity:** Medium
- **Since:** `In 2.2.0`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/sgd.rs:4472-4498, 4712-4720, 4808-4825`, `crates/rheon-core/src/fm.rs:455-512, 766-805`
- **What happens:** Three related defects affect `Sgd` and `Fm`:
  1. **Cross-target & unlabeled contamination in `InvScaling` (`sgd.rs:4491`, `fm.rs:783`):** Step size $\eta_{t,j} = \eta_0 / (1 + \lambda W_{\text{all}} / u_j)^p$ divides **all-row** `self.w_sum` by target `j`'s mean weight `unit_w`. After 10,000 unlabeled rows (`y = None`), the very first labeled row gets its step rate crushed by $100\times$; in multi-target streams where target 0 carries weight $10^6$ and target 1 carries weight $1$, target 1's learning rate is crushed by $3.16 \times 10^{-4}\times$.
  2. **State mutation on refused overflow steps (`sgd.rs:4476, 4812`, `fm.rs:775, 792`):** Unlike `Ftrl` (`ftrl.rs:412-416`), both `Sgd` and `Fm` update `own_size`, `w_target[j]`, and `kish` even when the gradient/step overflows and is skipped, advancing unlearned `0.0` weights past `min_weight`.
  3. **`Fm` quadratic scale non-equivariance (`fm.rs:455-512`):** `Fm` lacks feature standardization and logistic clamping; rescaling $x \mapsto 100 x$ scales pairwise interactions by $10^4$ and latent gradients by $10^6$, saturating `clip_gradient = 1e3`.
- **Evidence:** Direct source audit of `sgd.rs:4472-4825` and `fm.rs:455-805` at `0ab74ae5b` (50 untested `never3.txt` mutants in `fm.rs`, including `InvScaling` and overflow refusal).
- **A better answer:** Replace `self.w_sum` with `self.w_target[j]` in `InvScaling`, gate `own_size`, `w_target[j]`, and `kish` updates on `taught[j] == true` (matching `Ftrl`), and add online feature standardization + normalized step scaling to `Fm` (paired with `PLAN 902` / `GRA-05`).

<a id="mod-16"></a>
### MOD-16: `Krls` default frozen warmup scaler locks out ALD under unmonitored drift (`GRA-07`), and non-clocked `Calibration` `LagRing` pairs `label_clock` residuals in settlement order

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C1-14`); refined in Pass 2 Neon-XHigh (N1, noting opt-in `scale_drift_factor` / `scale_precision` in `krls.rs:207, 742`).
- **Kind / Builder:** `rheon.spec.krls(...)`, and any spec with `label_clock` + `horizon_rows` + `emit_calibration=True` (without `clock`).
- **Severity:** Low
- **Since:** `In 2.2.0`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/krls.rs:207, 584-635, 742, 868-905`, `crates/rheon-core/src/calibration.rs:145-195, 341-372`
- **What happens:** (1) Although `Krls` provides opt-in `scale_drift_factor` / `scale_precision` drift tracking (`krls.rs:207, 742`), its default frozen row-20 scaler never re-centers under sustained feature level shift: once $\|z_t - z_j\| > 39\ell$, $k(x_t, x_j)$ underflows to `0.0` against older atoms while $k(x_t, x_t) = 1 > \nu$, saturating the ALD dictionary and losing local kernel support (`GRA-07`). (2) When `Calibration` runs without a clock (`horizon_rows` `LagRing`) under `label_clock`, `LagRing` pairs each settled residual with the `L` most recently **settled** residuals rather than the `L` nearest prediction-order rows (companion to [MOD-46](#mod-46)).
- **Evidence:** Direct source audit of `krls.rs:207, 584-905` and `calibration.rs:145-372` at `0ab74ae5b`.
- **A better answer:** Under finite `half_life` / `forget < 1` in `Krls`, allow automatic re-anchoring/restart of the standardization frame when all active dictionary atoms fall outside kernel support; for `LagRing` under `label_clock`, order/index lag slots by prediction sequence index (or require clocked `ClockHac` once [MOD-46](#mod-46) is fixed).

<a id="mod-17"></a>
### MOD-17: `Bandit` (`scale_free`) computes unchecked `weight / age` on post-gap late rows, overflowing `own_size` to `+inf` for direct `rheon-core` callers (`BLOCKED_AT_PUBLIC_API`)

- **Pass attribution & IDs:** Found by Pass 2 Neon-XHigh (`N1-06`); resized to Low / internal defense-in-depth (`BLOCKED_AT_PUBLIC_API`) in live run (N3).
- **Kind / Builder:** Internal `rheon_core::bandit::Bandit` (`scale_free = true`, schema 74 default; Python builder `rheon.spec.bandit(...)`).
- **Severity:** Low (internal Rust defense-in-depth; blocked at the public `ModelBank` API)
- **Since:** `After 2.2.0` (absent in `v2.2.0:crates/rheon-core/src/bandit.rs`; introduced with schema 74 `scale_free`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/bandit.rs:1538-1544, 1619, 1693`, `crates/rheon-core/src/own_size.rs:94-97`, `crates/rheon-polars/src/stream.rs:3894-4306`
- **What happens:** Inside `Bandit::step_row_into` (`bandit.rs:1538-1544`), when `w_ctx_old < f64::MIN_POSITIVE`, `eq.own_size` is initialized via raw unchecked `age.map_or(weight, |a| weight / a)` instead of `crate::own_size::after_late` (`own_size.rs:94-97`), which checks `own > 0.0 && own.is_finite()`. For a direct `rheon-core` caller passing un-aged `weight = 1e50` and `age = 2^-900`, `weight / age` overflows to `+inf`, zeroing all arm evidence (`per_row(g) = 0.0`) and causing `Bandit::restore()` (`bandit.rs:1693`) to fail with `StateError::Damaged`.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 1): via `ModelBank` (`w_own = 1e50, delay = 2500, half_life = 1.0`), `save_bytes -> load_bytes` **succeeded cleanly** (`rows_fed = 4, inf_in_state = False`) because `stream.rs:3894` unconditionally pre-multiplies `w = w_own * age` before `hold_row_age(age)`, guaranteeing `w / age == w_own <= INPUT_BOUND = 1e100`. Thus the overflow is `BLOCKED_AT_PUBLIC_API` and affects only direct `rheon-core` misuse.
- **A better answer:** Replace the hand-rolled `age.map_or(weight, |a| weight / a)` at `bandit.rs:1544` with `crate::own_size::after_late(eq.own_size, weight, age)` so `rheon-core` upholds its own finiteness invariant without relying on `rheon-polars` pre-aging.

---

<a id="area-frs"></a>
## Forests, trees, rules, and tree ensembles (FRS)

<a id="mod-18"></a>
### MOD-18: `HalfSpaceTrees` first-window `warm_buf` starvation near `max_state_bytes` degrades/inverts ROC-AUC (`0.9897 -> 0.8187`, min `0.5183`; root cause of `ENS-08`)

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-01`, exact root cause of `ENS-08`); confirmed in Pass 2 Neon-XHigh (N1) & reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.half_space_trees(...)` (default `limits=None` `"learned"`, `max_state_bytes=262_144`)
- **Severity:** High
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/hst.rs:201, 297` already has `warm_row_cap` and admits 1-row headroom)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/hst.rs:201-219, 321-327, 644-671, 938-945, 1020-1064`
- **What happens:** Under default learned limits (`limits = None`), `HalfSpaceTrees` buffers first-window rows in `warm_buf` up to `warm_row_cap = floor((cap_bytes - state_bytes) / (8 * (k + 1)))`, and `HalfSpaceTreesCfg::validate` (`hst.rs:321-327`) accepts any config with headroom for just **1** row (`state_bytes() + warm_row_bytes() <= cap_bytes()`). At `n_trees = 8, height = 10, k = 2` under the default `max_state_bytes = 262_144`, `state_bytes()` consumes `262,073` bytes, leaving `71` bytes — **`warm_row_cap() = 2` rows** out of `window_rows = 250`! When window 1 closes, `(q05, q95)` and the entire 2,047-node reference mass array `r` are populated by replaying only those 2 reservoir rows scaled by `250 / 2 = 125`, leaving `2,026+` nodes at zero mass so normal window-2 points exit at depth 1–2 with anomaly score `> 0.99` and severe ROC-AUC collapse.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, 10 seeds of 500 2D Gaussian rows with 4-sigma anomalies in window 2, `n_trees = 8, height = 10, window_rows = 250`):
  - `max_state_bytes = 1 MiB`: 10-seed ROC-AUC **`mean = 0.9897`**, **`min = 0.9744`**.
  - `max_state_bytes = 262 KiB` (default): 10-seed ROC-AUC **`mean = 0.8187`**, **`min = 0.5183`** (near-random inversion; per-seed values `[0.915, 0.724, 0.776, 0.906, 0.921, 0.867, 0.738, 0.518, 0.899, 0.924]`).
- **A better answer:** Require `state_bytes() + min_warm_rows * warm_row_bytes() <= cap_bytes()` in `HalfSpaceTreesCfg::validate` when `has_learned_limits()` is true (`min_warm_rows = window_rows.min(64).max(19)`), refusing under-provisioned caps with the exact `raise_at_least` byte budget, or fit fixed-memory streaming quantile sketches in period 0 and populate reference masses over a full reference window before scoring.

<a id="mod-19"></a>
### MOD-19: `leaf_linear` (`HoeffdingTreeRegressor`, `HatRegressor`, `ArfRegressor`, `AmRules` default `Adaptive` leaves) breaks weight-scale invariance (`181.7x` MAE at `w = 1e-3`)

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-10`, elevating `FRS-05` to High); confirmed in Pass 2 Neon-XHigh (N1) & reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.hoeffding_tree_regressor(...)`, `rheon.spec.hat_regressor(...)`, `rheon.spec.arf_regressor(...)`, `rheon.spec.amrules(...)` (default `Adaptive` / `Model` leaves)
- **Severity:** High
- **Since:** `In 2.2.0` (`HoeffdingTreeRegressor` in `2.2.0`; expanded post-`2.2.0` to `AmRules`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/leaf_linear.rs:475-483, 560-615, 766`, `crates/rheon-core/src/hoeffding_tree_regressor.rs:25-32, 65-71`, `crates/rheon-core/src/amrules.rs:584-621`
- **What happens:** Although `QoObserver` split merit uses scale-invariant Kish $n = W^2 / W_2$ and `hoeffding_tree_regressor.rs:25-32` explicitly promises weight-scale invariance, `LeafLinear` breaks $w_t \mapsto c w_t$ in three places: (1) `PerceptronLeaf::std_of` (`leaf_linear.rs:476-482`) tests raw `self.w_sum <= 1.0` and divides by `self.w_sum - 1.0` (freezing standardized coordinates and slopes at `0.0` for the first `1 / c` rows when $c < 1$, and inflating variance by $1{,}000\times$ at `w_sum = 1.001`); (2) `PerceptronLeaf::update` (`leaf_linear.rs:581`) steps by raw `alpha = cfg.learning_rate * w_row`; and (3) `RidgeLeaf::solve_fit` (`leaf_linear.rs:766`) sets `pen = cfg.ridge / self.w_sum`, multiplying effective regularization by $1 / c$.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, `hoeffding_tree_regressor("ht", features=["x"], targets=["y"], weight="w")` on 500 noiseless linear rows `y = 3 * x`, evaluated over tail rows `300..500`):
  - `w = 1.0`: tail MAE = **`0.00833`**.
  - `w = 1e-3`: tail MAE = **`1.51320`** (**`181.7x` worse** despite identical data and uniform positive weights!).
- **A better answer:** Track `w2_sum` (or `KishSum`) inside `PerceptronLeaf` and `RidgeLeaf`: compute reliability variance $S / (W - W_2 / W)$ gated on Kish $n = W^2 / W_2 > 1$, scale `PerceptronLeaf` steps by normalized weight $w_t / (W_2 / W)$, and regularize `RidgeLeaf`'s average standardized Gram by `cfg.ridge / n_kish`.

<a id="mod-20"></a>
### MOD-20: `amf` (`AmfClassifier`, `AmfRegressor`) breaks row-weight scale invariance (`59.9x` MAE at `w = 1e-4`), suffers post-cap / drift inertia, and incurs pointer-chased layout cost (`FRS-06`, `AMF-01`)

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-11`, linking `FRS-06` & `AMF-01`); confirmed in Pass 2 Neon-XHigh (N1) & reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.amf_regressor(...)`, `rheon.spec.amf_classifier(...)`
- **Severity:** High
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/amf/classifier.rs:234` and `v2.2.0:crates/rheon-core/src/amf/regressor.rs:285` already multiply `cfg.step * w`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/amf/classifier.rs:230-241, 286-312`, `crates/rheon-core/src/amf/regressor.rs:286-299, 341-348, 380-415, 994-998`
- **What happens:** (1) **Row-weight scale non-invariance:** `AmfRegressor` (`amf/regressor.rs:341-345`) updates CTW log-weights via unnormalized `delta = cfg.step * w * loss`, and `AmfClassifier` (`amf/classifier.rs:232-236`) uses unnormalized `denom = self.w_sum + cfg.dirichlet * nc` and `delta = cfg.step * w * ln(p_y)`. At small uniform weights ($w = 10^{-4}$), `log_weight` barely moves (pinning CTW pruning at shallow root averages) and `w_sum << dirichlet` pins classifier probabilities to $1/C$; at large weights ($w = 10^4$), single noisy rows collapse CTW mixtures. (2) **Drift inertia & pointer-chased latency (`AMF-01`):** Undecayed `w_sum`/`log_weight` and permanent post-cap partition freeze (`tree_limit = before_nodes` at `regressor.rs:994-998`) cause $O(1/t)$ post-drift adaptation lag, while 2–3 heap `Vec<f64>` allocations per node (`box_min`, `box_max`, class counts) and separate score/learn traversals cause ~600–800 pointer chases per row.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, `amf_regressor("amf", features=["x"], targets=["y"], weight="w")` on 500 rows `y = 3 * x`, tail rows `300..500`):
  - `w = 1.0`: tail MAE = **`0.03082`**.
  - `w = 1e-4`: tail MAE = **`1.84745`** (**`59.9x` worse**!).
  - `w = 1e4`: tail MAE = **`0.01556`** (different trajectory across identical data).
- **A better answer:** Normalize `w` by running mean row weight $\bar{w}$ (`own_size`) in `step * (w / w_bar)` and `dirichlet * w_bar`; pack node bounding boxes and counts into flat per-tree arena slabs (`Vec<f64>` indexed by `node_idx * k`) fusing single-target traversal; and add optional exponential forgetting on leaf stats and CTW log-weights.

<a id="mod-21"></a>
### MOD-21: Missing `hold_row_age` (`PLAN 880` gap) under `label_clock` corrupts wrapped `ensemble` learners, `PoolCalibrator`, and `breaks`, and fails to refuse `bocpd(hazard=None)`

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-12`); confirmed in Pass 2 Neon-XHigh (N1, N2) & reproduced in live run (N3). *(Cross-referenced from [CHG](#area-chg) for `breaks` and `bocpd`.)*
- **Kind / Builder:** `rheon.spec.online_bagging_regressor(...)`, `rheon.spec.online_bagging_classifier(...)`, `rheon.spec.online_boosting_classifier(...)`, `rheon.spec.breaks(...)`, `rheon.spec.bocpd(...)` with `label_clock=...`
- **Severity:** High
- **Since:** `After 2.2.0` (`hold_row_age` and `ensemble/wired.rs` introduced post-`v2.2.0` in `PLAN 880`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-polars/src/stream.rs:4300-4306`, `crates/rheon-core/src/ensemble/wired.rs:124-273`, `crates/rheon-core/src/ensemble/pool_calibrator.rs:311-340`, `crates/rheon-core/src/breaks.rs:607, 637-645`, `crates/rheon-core/src/breaks/factor.rs:274-318`, `crates/rheon-polars/src/spec/label_clock.rs:212-214`
- **What happens:** When delayed rows settle out of order under `label_clock`, `stream.rs:4300-4306` calls `model.hold_row_age(age)` ($\text{age} = \lambda^{n-p}$) before stepping with `d_clock = 0.0, w = w_own * age`. Four Shard 2 surfaces missed this `PLAN 880` contract:
  1. `Wired` (`ensemble/wired.rs:124-273`) inherits the no-op `hold_row_age`, silently dropping `age` before reaching wrapped base learners (`ewridge`, `rls`, `glm`, `sgd`, etc.), biasing every member's `own_size` downward on unit-weight delayed streams and distorting scaled ridges/priors.
  2. `PoolCalibrator::learn_with` (`pool_calibrator.rs:311-340`) adds `w * w = age^2 * w_own^2` instead of `age * w_own^2` into `w2`, inflating step gain $\eta$ on stale labels.
  3. `Breaks` lacks `hold_row_age`: unit-weight late rows arrive with `w = age != 1`, flipping `self.weighted = true`, adding `1.0` instead of `age^m` to `self.geo`, corrupting 5 unequal-power `(p != q)` moments in `breaks/factor.rs`, and splitting `TwinFit` windows in settlement order.
  4. `spec/label_clock.rs:212` refuses only `ModelKind::Bocpd { hazard: Some(_), .. }`, silently accepting default `bocpd(hazard=None)` (constant hazard `1/250`) and scrambling sequential run lengths in settlement order.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, 60-row unit-weight stream with 10 delayed rows settling at `lt = 58.0`, `half_life = 10.0`):
  - Direct `rls` `own_size` (`"sized"`): `[1.0 default]` (exact).
  - `online_bagging_regressor` wrapping identical `rls` (`n_models = 2`): **`own_size = [0.8719, 0.9543]`** (corrupted below `1.0`!).
  - `rp.spec.bocpd("bc", features=["x"], clock="t", label_clock="lt", gap_cap=100.0)` (`hazard=None`): **accepted without refusal**.
- **A better answer:** Forward `hold_row_age(age)` through `Wired` and `EnsembleMember` to every wrapped base learner and `PoolCalibrator` (`w2 += (w / age) * w`, `eta` scaled by `age`); refuse `label_clock` unconditionally on `ModelKind::Bocpd { .. }` and `ModelKind::Breaks { .. }` (both inherently sequential in observation order).

<a id="mod-22"></a>
### MOD-22: `HoeffdingTreeRegressor` `kish_t2` + `TargetVar::add` yields `t^2 = +inf` (`p = 0`) and falsely splits a 100% constant unit-weight target stream (`y === 0.3`)

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C4-03`, surfaced via `origin/mutants-sweep:sweep/never3.txt`); **live-confirmed in Shard N3**, settling Pass 1 vs Pass 2 N1 in favor of Pass 1 (pure unit weights DO split!).
- **Kind / Builder:** `rheon.spec.hoeffding_tree_regressor(...)` (also shared `kish_t2` / `QoObserver` path in `hat_regressor`, `arf_regressor`)
- **Severity:** High
- **Since:** `After 2.2.0` (`kish_t2` absent in `v2.2.0:crates/rheon-core/src/hoeffding_tree_regressor.rs`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/hoeffding_tree_regressor.rs:670-695, 1280-1325`, `crates/rheon-core/src/hoeffding_tree_regressor/qo.rs:208-226, 1236-1305`
- **What happens:** On a 100% constant target stream $y_i \equiv 0.3$ (a non-dyadic `f64`) with **unit weights** $w_i \equiv 1.0$, every `QoObserver` bucket individually stays exact (`mean = 0.3, s = 0.0`). At `grace_period = 200`, however, `QoObserver::best_split` merges consecutive buckets via `TargetVar::add` (`qo.rs:208-226`): merging `(n = 6, m = 0.3)` and `(n = 1, m = 0.3)` computes `(6.0 * 0.3 + 1.0 * 0.3) / 7.0 = 0.29999999999999993339` (**1 ULP below `0.3`**) while keeping `left.s = 0.0`, whereas the right bucket keeps `right.mean = 0.3, right.s = 0.0`. Combining them yields positive `pre_obs.s = 2.08e-32` (`vr = 1.046e-34 > 0`). Inside `kish_t2` (`hoeffding_tree_regressor.rs:683-692`), `pooled == 0.0` while `d = l.mean - r.mean = -5.55e-17 != 0.0`, hitting `if d != 0.0 && d.is_finite() { f64::INFINITY }` and returning **`t^2 = +inf` (`p = 0 < delta`)**, recursively splitting zero-signal constant targets! (The identical branch breaks target scale equivariance on noise scaled to $\sigma_y \approx 10^{-161}$ where `l.s` and `r.s` underflow to `0.0`.)
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, `hoeffding_tree_regressor("ht", features=["x"], targets=["y"], grace_period=200.0, radius=0.5)` on pure unit-weight `y === 0.3, w === 1.0`):
  - `x = [0.0]*193 + [1.0] + [2.0]*6 + [0,1,2]*10`: **`splits_in_tree = 1`** (spurious split on constant `y`).
  - `x = [float(i % 7) for i in range(400)]`: **`splits_in_tree = 1`** (spurious split on simple periodic feature + constant `y`).
- **A better answer:** In `kish_t2` and `variance_reduction[_kish]`, treat `|l.mean - r.mean|` within Chan-merge rounding (`<= 16 * f64::EPSILON * max(|l.mean|, |r.mean|)`) as exact `0.0`, gate `pre_obs.s` with `variance_is_usable`, and return `0.0` / `None` rather than `f64::INFINITY` whenever `pooled == 0.0` could result from squaring underflow (`|d| < f64::MIN_POSITIVE.sqrt()`).

<a id="mod-23"></a>
### MOD-23: `Sgt` (`SgtClassifier`, `SgtRegressor`) inverts overflowed variance into `p_val = 0.0` (spurious splits at `1e90`) and breaks weight-scale invariance across `F(1, W - 1)`, `2*gamma/W`, and `grace_period`

- **Pass attribution & IDs:** Found by Pass 2 Neon-XHigh (`N1-09`); reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.sgt_regressor(...)`, `rheon.spec.sgt_classifier(...)`
- **Severity:** High
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/sgt.rs:30, 1080`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/sgt.rs:242-257, 700-740, 1020-1088`, `crates/rheon-core/src/hoeffding_tree_regressor/qo.rs:182-190`
- **What happens:** Two compounding defects break `SgtTree` split inference:
  1. **Overflow-to-zero variance inversion (`sgt.rs:251-255, 1075-1085`):** In `GradHessStats::delta_loss_var`, when `s_raw = d2 * g_s + 0.25 * d2^2 * h_s + d2 * delta * gh_c` overflows to `+inf` (reachable on valid targets `|y| ~ 1e90 << INPUT_BOUND = 1e100`), `!s_raw.is_finite()` is silently mapped to **`s = 0.0`**. (`TargetVar::var()` at `qo.rs:185-187` likewise maps overflowed `s / (n - 1) == +inf` to `0.0`.) Then `update_with_grad_hess` (`sgt.rs:1076-1085`) falls into the `else` branch for `!(loss_var > 0.0 && loss_var.is_finite())` and returns **`p_val = 0.0 < delta`**, interpreting **infinite overflow variance as infinite certainty** and splitting pure noise!
  2. **Total weight-scale non-invariance (`sgt.rs:700-703, 1020-1085`):** `SgtTree` omits $W_2 = \sum w_i^2$ entirely and plugs raw $W = \sum w_i$ into `grace_period`, `total_w > 1.0`, split penalty `2 * gamma / total_w`, `TargetVar::var()`, and `f_stat = total_w * loss_mean^2 / loss_var` with `f_sf(f_stat, 1.0, total_w - 1.0)` (also omitting the `0.5` factor for the one-sided test). Scaling `w -> c * w` scales `F` and `df2` by $c$ and `penalty` by $1/c$: small weights stall updates indefinitely while large weights over-split pure noise violently.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 1):
  - **(a) `1e90` pure noise (`y ∈ {1e90, 2e90}`):** **`n_unique_preds = 3`** (spurious split caused by overflowed variance mapped to `0.0`).
  - **(b) Pure `N(0, 1)` noise across uniform weights (`grace_period = 200.0`):** `n_unique_preds` = **`{0.01: 1, 1.0: 1, 100.0: 219, 1000.0: 399}`** (massive false tree growth at `w >= 100`!).
- **A better answer:** Propagate `None` / `f64::INFINITY` on `s_raw` overflow in `delta_loss_var` and reject splits whenever `!loss_var.is_finite()`; add normalized Kish $W_2$ tracking (`incremental_kish_n`, `kish_n`, `reliability_var`) to `GradHessStats` and `SgtQoSlot` matching `HoeffdingTreeRegressor`, and scale the one-sided $p$-value by `0.5 * f_sf(...)`.

<a id="mod-24"></a>
### MOD-24: Unweighted `Adwin` error updates across `AmRules`, `Hat*`, `Arf*`, and `ensemble` create an `O(1)` drift-pruning discontinuity as `weight -> 0+`

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-24`); confirmed in Pass 2 Neon-XHigh (N1).
- **Kind / Builder:** `rheon.spec.amrules(...)`, `rheon.spec.hat_classifier(...)`, `rheon.spec.hat_regressor(...)`, `rheon.spec.arf_classifier(...)`, `rheon.spec.arf_regressor(...)`, `rheon.spec.online_bagging_*`, `rheon.spec.online_boosting_classifier(...)`
- **Severity:** Medium
- **Since:** `In 2.2.0` (mixed `2.2.0` & post-`2.2.0` learners)
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/amrules.rs:1072-1081`, `crates/rheon-core/src/ensemble/bagging.rs:774-780, 1522-1530`, `crates/rheon-core/src/ensemble/boosting.rs:887-896`, `crates/rheon-core/src/hat.rs:515-535`
- **What happens:** Across adaptive trees, rule learners, and ensemble wrappers, `weight == 0.0` skips `Adwin` updates completely, whereas **any** positive weight `weight >= f64::MIN_POSITIVE` (e.g., `1e-15`) feeds the row's error into `Adwin::update(...)` with **full unit count `1`**. Forty negligible-weight noisy rows (`weight = 1e-12`) barely perturb learner weights (`\Delta w_sum = 4e-11`), yet fill ADWIN's newer sub-window with 40 unit-weight errors and delete/replace trained rules, subtrees, or ensemble members.
- **Evidence:** Direct source audit of `amrules.rs:1072-1081`, `bagging.rs:774-780, 1522-1530`, `boosting.rs:887-896`, and `hat.rs:515-535` at `0ab74ae5b`.
- **A better answer:** Equip `Adwin` buckets with importance-weighted sums `(sum_wx, sum_w, sum_w2)` and evaluate Hoeffding/Bernstein cut thresholds using Kish effective counts $n_{\text{eff}} = W^2 / W_2$, ensuring smooth continuity as $w \to 0^+$ and exact weight-scale invariance.

<a id="mod-25"></a>
### MOD-25: `Sgt` (`SgtClassifier`, `SgtRegressor`) silently drops positive subnormal weights `< f64::MIN_POSITIVE`

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-27` Part 1); refined & resized from Medium to Low in Pass 2 Neon-XHigh (N1, falsifying fixed-bin and `w * w` sub-claims and superseding with [MOD-23](#mod-23)).
- **Kind / Builder:** `rheon.spec.sgt_regressor(...)`, `rheon.spec.sgt_classifier(...)`
- **Severity:** Low
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/sgt.rs:114` and `v2.2.0:crates/rheon-core/src/sgt/regressor.rs:444`)
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/sgt.rs:111`, `crates/rheon-core/src/sgt/regressor.rs:433`, `crates/rheon-core/src/sgt/classifier.rs:490`
- **What happens:** `SgtRegressor`, `SgtClassifier`, and `GradHessStats` silently drop any positive weight `< f64::MIN_POSITIVE` (`2.225e-308`), creating an abrupt threshold relative to `w > 0.0` models (and note that at the Polars API boundary, `WEIGHT_FLOOR = 1e-100` already filters non-decayed inputs, restricting impact to extreme decay/core callers).
- **Evidence:** Source verification of `sgt.rs:111`, `sgt/regressor.rs:433`, `sgt/classifier.rs:490` at `0ab74ae5b` (and `v2.2.0`).
- **A better answer:** Resolve alongside [MOD-23](#mod-23) by normalizing incoming weights in `Sgt` via exponent-rescaled `KishSum` / running weight scale rather than gating on raw `f64::MIN_POSITIVE`.

<a id="mod-26"></a>
### MOD-26: Python `_spec_ensemble.py` retains stale `1..256` `n_models` docstrings, and `_spec.py` omits tree/ensemble integer floor bounds (`PY-13`)

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-30`); confirmed in Pass 2 Neon-XHigh (N1).
- **Kind / Builder:** `rheon.spec.online_bagging_*`, `rheon.spec.online_boosting_classifier`, `rheon.spec.amf_*`, `rheon.spec.hoeffding_tree_*`, `rheon.spec.amrules`, `rheon.spec.sgt_*`
- **Severity:** Low
- **Since:** `After 2.2.0` (`python/rheon/_spec_ensemble.py` absent in `v2.2.0`; Rust `PLAN 700` cap removal was already in `v2.2.0:ensemble.rs:942`)
- **Checked:** `read (0ab74ae5b)`
- **Where:** `python/rheon/_spec_ensemble.py:130, 389, 646`, `crates/rheon-core/src/ensemble/bagging.rs:26`, `crates/rheon-core/src/ensemble/boosting.rs:36`, `python/rheon/_spec.py:456-515`
- **What happens:** (1) `_spec_ensemble.py` (`L130, 389, 646`) and Rust doc comments (`bagging.rs:26`, `boosting.rs:36`) still state `n_models` is `1..256` even though `PLAN 700` lifted that ceiling (`ensemble.rs:1194`). (2) `_spec.py`'s `_AT_LEAST_ONE` and `_FLOOR` omit `n_models`, `n_estimators`, `max_nodes`, `max_rules`, `max_slots`, `adwin_max_width`, and `adwin_max_buckets`, causing negative inputs like `n_estimators = -1` to tell users `"Set n_estimators to 0 or more"`, while `0` passes spec construction only to fail later in `ModelBank(...)` (`PY-13`).
- **Evidence:** Direct source audit of `_spec_ensemble.py`, `_spec.py:456-515`, `bagging.rs:26`, and `boosting.rs:36` at `0ab74ae5b`.
- **A better answer:** Add `n_models`, `n_estimators`, `max_nodes`, `max_rules` to `_AT_LEAST_ONE` and `max_slots` (`>= 2`), `adwin_max_buckets` (`>= 2`), `adwin_max_width` (`>= 32`) to `_FLOOR` in `python/rheon/_spec.py`, and update the `n_models` docstrings to match `max_state_bytes`-bounded behavior.

---

<a id="area-gar"></a>
## The GARCH family, `dcc`, `deco`, `dist_fit`, and `tails` (GAR)

> **Area cross-references:** `garch/series.rs:584` raw `w * w` underflow is tracked with `N1-04` in [MOD-30](#mod-30); `dcc.rs:1126` raw `w * w` underflow is tracked in [MOD-33](#mod-33).

<a id="mod-27"></a>
### MOD-27: `deco(level="bounded")` pools raw `u_t = g_{n_t}(r_t)` across changing active column counts `n_t`, jumping emitted `rho` discontinuously (`0.500 -> 0.295`)

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-08`); confirmed in Pass 2 Neon-XHigh (N1).
- **Kind / Builder:** `rheon.spec.deco(..., level="bounded")`
- **Severity:** High
- **Since:** `In 2.2.0`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/deco.rs:1320-1385`
- **What happens:** Equicorrelation PSD requires $\rho \in (-1/(n_t - 1), 1)$, where $n_t$ is the active (observed, non-constant) column count at row $t$. `Deco::learn_bounded` transforms each row's raw correlation via an $n_t$-dependent bijection $u_t = g_{n_t}(r_t)$, averages $u_t$ exponentially into a single scalar `u_bar[bi]` across rows whose $n_t$ changes, and then inverts `u_bar[bi]` via $g_{n_t}^{-1}(\bar{u})$ using **only the current row's count `nb = n_t`** (`deco.rs:1377`). Because $g_2 \ne g_{20}$ (the lower bound shifts from $-1$ to $-1/19$), pooling coordinates from incompatible charts is non-identifiable: after 500 rows with 2 active columns at true $\rho = 0.500$ (`u_bar = g_2(0.500) = 0.268`), a single perturbation of `1e-6` on the other 18 columns even at weight `w = 1e-12` switches `nb = 2 -> 20` and jumps emitted `rho` discontinuously from `0.500` to `g_inv(0.268, 20) = 0.295`!
- **Evidence:** Direct source & analytical proof on `deco.rs:1320-1385` at `0ab74ae5b`.
- **A better answer:** Accumulate decayed average pairwise correlation $\bar\rho$ directly in dimension-free correlation space (or Fisher-$z$ space) and project onto $(-1/(n_{\text{active}} - 1) + \varepsilon, 1 - \varepsilon)$ only at emission, rather than pooling incompatible $g_{n_t}$ chart values into one scalar `u_bar`.

<a id="mod-28"></a>
### MOD-28: `Garch` decayed `learn_as::<true>` unconditionally computes unused `z^4` (`z2 * z2`), silently dropping valid finite `dist="t"` / `"skewt"` shocks (`r = 1e80`)

- **Pass attribution & IDs:** Found by Pass 2 Neon-XHigh (`N1-12`); reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.garch(..., dist="t" | "skewt", half_life=...)`
- **Severity:** Medium
- **Since:** `After 2.2.0` (`mean_z4` / `z2 * z2` absent in `v2.2.0:crates/rheon-core/src/garch/series.rs`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/garch/series.rs:581-588, 635-642`, `crates/rheon-core/src/garch/decay.rs:225-229`
- **What happens:** Under finite `half_life` (`DECAY == true`), `garch/series.rs:581-588` unconditionally computes `mean_z4 = self.mean_z4 + a * (z2 * z2 - self.mean_z4)` and aborts the entire row update (including `self.filter.push`) whenever `!mean_z4.is_finite()` (`|z| > 1.34e77`, well below `INPUT_BOUND = 1e100`). Yet `garch/decay.rs:225-229` only reads `mean_z4` for Gaussian QML (`dist="normal"`) and hardcodes `c_z = 1.0` for `dist="t"` and `dist="skewt"` — whose score weight $w_t z^2 = \frac{(\nu + 1) z^2}{\nu - 2 + z^2} \le \nu + 1$ is strictly bounded as $|z| \to \infty$. Thus decayed Student-$t$ / skewed-$t$ GARCH silently drops valid finite shocks in `(1.34e77, 1e100]` due to an unused fourth-power overflow.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 1, `garch(dist="t", df=5)` warmed on 100 normal rows, then shocked):
  - `shock = 1e70`: `hl = inf` updates (`0.338 -> 6.66e130`); `hl = 200.0` updates (`0.289 -> None`).
  - **`shock = 1e80` (`<< INPUT_BOUND = 1e100`)**: `hl = inf` updates (`0.338 -> 6.66e150`, `changed = True`), whereas **`hl = 200.0` is bit-for-bit unchanged (`0.28872373619713804 -> 0.28872373619713804`, `changed = False`)**!
- **A better answer:** Compute `mean_z4` only when `matches!(cfg.dist, GarchDist::Normal)` (saturating `mean_z4` rather than discarding `filter.push` when `z2` is finite), and evaluate the Student-$t$ ratio as $(\nu + 1) / ((\nu - 2) / z^2 + 1)$ for $|z| > 10^{75}$ so even `z * z` never overflows up to `INPUT_BOUND`.

<a id="mod-29"></a>
### MOD-29: Committed `PLAN 907` design flaws: Gaussian QML sample-kurtosis gate diverges under heavy tails / censors crash bars, and `gmm` even/odd interleaved split leaks lag-1 autocorrelation

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-15`, `C1-10` Part 1); refined & resized from High to Medium in Pass 2 Neon-XHigh (N1, noting `garch/decay.rs:226` already sets `c_z = 1.0` for `dist="t"`/`"skewt"`). *(Cross-referenced from [SKT](#area-skt) for `gmm`.)*
- **Kind / Builder:** Committed design `PLAN 907` (`d151dff3b`) targeting `rheon.spec.garch(...)`, `rheon.spec.dcc(...)`, and `rheon.spec.gmm(...)` (addressing `GAR-01..08`, `SKT-01`).
- **Severity:** Medium (resized from High in Pass 2 N1 because `dist="t"`/`"skewt"` already bypass `c_z`, narrowing the kurtosis divergence to Gaussian QML `dist="normal"` on heavy-tailed returns + crash censoring + `gmm` interleaved split)
- **Since:** `Design on main (bf97942..0ab74ae5b)`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `docs/records/PLAN.md:954` (`PLAN 907`), `crates/rheon-core/src/garch/decay.rs:225-229`, `crates/rheon-core/src/dcc.rs:950-1080`, `crates/rheon-core/src/cluster/gmm.rs:340-480`
- **What happens:** Three architectural flaws appear in `PLAN 907` before coding:
  1. **Gaussian QML sample kurtosis $\hat{c}_z$ under heavy tails and crashes:** When default Gaussian QML `garch`/`dcc` runs on heavy-tailed financial returns ($\nu \le 4$, where $\mathbb{E}[z_t^4] = \infty$), $\hat{c}_z = \widehat{\mathbb{E}}[(z_t^2 - 1)^2]$ grows unboundedly as $O(T^{4/\nu - 1})$; worse, on a market crash ($|r_t| = 8\sigma_t$), both $\hat{c}_z$ and the instantaneous gradient $d_t$ spike simultaneously, pro-cyclically censoring volatility/correlation forecasts during crashes if left unlatched.
  2. **`gmm` even/odd interleaved row split (`SKT-01`):** Splitting warm-up rows into even `{0, 2, 4, ...}` vs odd `{1, 3, 5, ...}` only mimics independent CV on i.i.d. data. On persistent time series ($x_t = 0.95 x_{t-1} + \varepsilon_t$), odd row $x_{2m+1}$ sits one step from even neighbors $x_{2m}, x_{2m+2}$, so $K > 1$ components fitted to local trajectory segments still beat $K = 1$ on odd rows on a purely unimodal AR(1) stream.
  3. **Un-HAC-scaled likelihood ratios & axiom over-generalization:** Under volatility clustering or `embargo` overlap, un-HAC-scaled likelihood differences over-reject the null unless studentized by HAC variance (Vuong-HAC); and the axiom *"a gate withholds only what more rows cure"* does not hold when `half_life` caps steady-state $n_{\text{kish}}^*$ below identifiability.
- **Evidence:** Direct audit of `docs/records/PLAN.md:954` (`d151dff3b`) and `garch/decay.rs:226` at `0ab74ae5b`.
- **A better answer:** For `garch`/`dcc`, separate initial identification from online shock gating (do not let single-bar $z_t^4$ spikes re-close an identified volatility filter during market crashes); for `gmm`, replace even/odd interleaving with contiguous temporal block splits separated by empirical decorrelation lag (or autocorrelation-adjusted BIC/ICL $n_{\text{eff}} = n(1 - \hat\rho_1)/(1 + \hat\rho_1)$).

---

<a id="area-hfq"></a>
## High-frequency models: `realized`, `power_variation`, `rcov`, `hawkes`, `bars` (HFQ)

> **Area cross-references:** `realized/series.rs` and `power_variation/series.rs` raw `w * w` underflow are in [MOD-33](#mod-33). `Bars::finish()` out-of-clock-order flush (`C4-07`) is tracked in [CC-17](CROSS-CUTTING.md#cc-17). Pass 1 `C2-19` (`hawkes` spectral-radius clamp) was falsified (see [Falsified claims](#falsified-model-claims)).

<a id="mod-30"></a>
### MOD-30: `hawkes` marks (`m = 1e-165`) bypass `WEIGHT_FLOOR` and trigger permanent `m * m` underflow lockout (`0/200` served), plus 4 newly identified raw-`w * w` siblings (`bocpd`, `sarima`, `garch`, `calibration`)

- **Pass attribution & IDs:** Found by Pass 2 Neon-XHigh (`N1-04`, expanding Pass 1's raw-`w * w` audit by +5 modules); resized from High to Medium in live run (N3). *(Part of the systemic raw-`w * w` family alongside [MOD-09](#mod-09) and [MOD-33](#mod-33).)*
- **Kind / Builder:** `rheon.spec.hawkes(...)` (live public trigger via marks); plus siblings `rheon.spec.bocpd(...)` (core-only), `rheon.spec.sarima(...)`, `rheon.spec.garch(...)`, and `emit_calibration=True` (`Coverage::w2`).
- **Severity:** Medium (resized from High post-N3: headline `bocpd` `w <= 1e-162` is blocked at the public API by `WEIGHT_FLOOR = 1e-100` and `bocpd` refuses `half_life`, **but sibling `hawkes` marks bypass `WEIGHT_FLOOR` and reproduce `0/200` permanent lockout live at the public API**, while `sarima`/`garch`/`calibration` remain vulnerable under legal aged weights)
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/bocpd.rs:401`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/hawkes.rs:1158, 1165`, `crates/rheon-core/src/bocpd.rs:400-409, 1585`, `crates/rheon-core/src/sarima/est.rs:1013, 1703, 2170`, `crates/rheon-core/src/garch/series.rs:584`, `crates/rheon-core/src/calibration.rs:712, 761`
- **What happens:** Five additional modules missed by Pass 1 square raw weights or event marks directly without scale normalization:
  1. **`hawkes.rs:1158, 1165` (public API live trigger):** Event marks $m_t > 0$ are checked with `usable(m)` (no `WEIGHT_FLOOR`), and `q`/`q2` accumulate raw `m * m`. For valid marks $m \le 10^{-162}$, `m * m` underflows to `0.0`, zeroing `q2`, driving `error_inflation = +inf`, and permanently locking out `hawkes` (`0/200` served).
  2. **`bocpd.rs:400-409` (`scale_settled`, core-only at public API):** Computes `(a + w, b + w * w)` without `w_max` scaling, locking out direct `rheon-core` callers forever for `w <= 1e-162` (contradicting `bocpd.rs:146`); blocked via `ModelBank` because `WEIGHT_FLOOR = 1e-100` skips `w < 1e-100` and `bocpd` rejects `half_life`.
  3. **`sarima/est.rs:1013, 1703, 2170`, `garch/series.rs:584`, `calibration.rs:712, 761`:** Raw `w * w` / `f * f * w2` underflows under legal `w = 1e-100` combined with decay or `label_clock` aging, zeroing `kish()`, locking `garch` `localized() == false`, or producing `NaN` coverage variance.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 1):
  - `bocpd`: `w = 1.0` -> `191/200` served (`skipped = 0`); `w = 1e-100` -> `191/200` (`skipped = 0`); `w = 1e-165` -> `0/200` (`skipped = 200`, blocked by `WEIGHT_FLOOR`; `half_life` refused).
  - **`hawkes` marks (`kernel_decays = [1.0]`, `half_life = inf`, 200 rows):** `mark = 1.0` -> `194/200` served; `mark = 1e-100` -> `195/200` served; **`mark = 1e-165` -> `0/200` served (`last_reason = "above_max_error_inflation"`)**!
- **A better answer:** Consolidate all 15+ raw `w * w` / `m * m` accumulators across [MOD-09](#mod-09), [MOD-30](#mod-30), and [MOD-33](#mod-33) onto one shared exponent-rescaled `sqsum::Squares` / `KishSum` primitive (and normalize `scale_settled` by `w_max`) so scale invariance holds across the entire normal `f64` exponent range.

<a id="mod-31"></a>
### MOD-31: `rcov(spot_bandwidth=...)` lag-1 microstructure noise cancellation uses split-step `lambda_2` across zero-weight rows (violating Hard Rule 9) and treats `w > 0` as unit weight

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-09`); refined & resized from High to Medium in Pass 2 Neon-XHigh (N1, confirming `rcov/spot.rs:141-225` implements `clock_next` so `ModelBank` preserves zero-weight spans).
- **Kind / Builder:** `rheon.spec.rcov(..., spot_bandwidth=...)`
- **Severity:** Medium (resized from High in Pass 2 N1 because `ModelBank` advances zero-weight spans via `clock_next`)
- **Since:** `After 2.2.0` (`crates/rheon-core/src/rcov/spot.rs` absent in `v2.2.0`; introduced in `PLAN 789`)
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/rcov/spot.rs:141-225, 251-298`, `crates/rheon-core/src/rcov.rs:1716, 1726-1728`
- **What happens:** When a zero-weight row (`weight = 0.0`, $\Delta t_1 > 0$) sits between two positive-weight returns (with second step $\Delta t_2 > 0$), `ModelBank`'s `clock_next` decays `self.s` by $\lambda_1 = e^{-\Delta t_1 / h}$ and the next return decays `self.s` by $\lambda_2 = e^{-\Delta t_2 / h}$ (total decay $\lambda_1 \lambda_2$), **but `spot.rs:280, 292` evaluates the lag-1 bid-ask bounce cancellation weight `0.5 * (1.0 + lam)` and readiness denominator `V` using only $\lambda_2$ instead of $\lambda_1 \lambda_2$**. Inserting a zero-weight row therefore mutates all subsequent spot covariance estimates (violating Hard Rule 9). Separately, direct `OnlineModel::step_row_into(..., weight = 0.0)` without `clock_next` drops $\Delta t_1$, and `rcov.rs:1716, 1726` increments `w_sum += 1.0` identically for every `weight > 0.0`.
- **Evidence:** Direct source audit of `rcov/spot.rs:141-298` and `rcov.rs:1716-1728` at `0ab74ae5b`.
- **A better answer:** Accumulate unlearned elapsed intervals inside `Spot::pending_d_clock` so $\lambda = e^{-(\Delta t_1 + \Delta t_2)/h}$, covered span $D$, readiness $V$, and lag-1 noise cancellation $\frac{1}{2}(1 + \lambda)$ are computed once per learned return from the true inter-return span (evaluating read-only queries at `pending_d_clock + d_clock`), making zero-weight rows exact trajectory no-ops.

<a id="mod-32"></a>
### MOD-32: `realized` omits `NW / TW` multi-session factor on `tv` / `tq` (`-2/S` permanent bias), mixes scaling in `bns`, and understates decayed heteroskedastic `bns` variance up to `2x`

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-18`); confirmed in Pass 2 Neon-XHigh (N1).
- **Kind / Builder:** `rheon.spec.realized(...)` (with `session` / `gap_cap` or finite `half_life`)
- **Severity:** Medium
- **Since:** `In 2.2.0`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/realized/series.rs:372, 493-522`
- **What happens:** (1) When session breaks invoke `clear_lags()` across $D$ sessions of $S$ bars each, `series.rs:493` multiplies bipower variation `bv` by `NW / PW = S / (S - 1)` to remove boundary bias, **but leaves tripower `tv` (`L498`) and tripower quarticity `tq` (`L501`) unscaled**, leaving a permanent asymptotic downward bias of $-2/S$ ($-2.6\%$ at $S = 78$, $-8.3\%$ at $S = 24$) that never vanishes as $D \to \infty$. Worse, `bns` (`L508-518`) combines **scaled** `bv` with **unscaled** `tq` in $\text{TQ}/\text{BV}^2$, systematically inflating BNS jump statistics on continuous multi-session paths. (2) Under finite `half_life` and time-varying volatility, `series.rs:512` approximates $\vartheta \sum w_j^2 \sigma_j^4$ by `(w2 / w) * tq` $= \vartheta (\sum w_j^2 / \sum w_j) \sum w_j \sigma_j^4$, which by Chebyshev's sum inequality understates true variance by up to **$2\times$** whenever volatility recently increased, inflating BNS $z$-scores by up to $\sqrt{2}$.
- **Evidence:** Direct algebraic proof verified against `realized/series.rs:372, 493-522` at `0ab74ae5b`.
- **A better answer:** Track triple-weight sum `tw` (`+8` bytes) to scale `tv` and `tq` by `nw / tw`, and accumulate squared-weight quarticity `tq_w2` (decayed by $\lambda^2$, `+8` bytes) for the exact heteroskedastic BNS variance denominator.

---

<a id="area-mom"></a>
## Moments, covariance, PCA, and dependence (MOM)

> **Area cross-references:** `ewm_moments` `STA-02` damaged load ([CC-13](CROSS-CUTTING.md#cc-13)), `ewm_profile(stat="quantile")` hardcoded `center = 0.0` ([CC-29](CROSS-CUTTING.md#cc-29)), and `ewm_profile` per-row `chrono_tz::Tz` parsing ([CC-24](CROSS-CUTTING.md#cc-24)) are tracked in [CROSS-CUTTING.md](CROSS-CUTTING.md).

<a id="mod-33"></a>
### MOD-33: Systemic raw `w * w` underflow across 9 models (`streampca`, `dcc`, `gmm`, `dependence`, `realized`, `power_variation`, `tdigest`, `ddsketch`, `pool_calibrator`)

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-13`, expanding `SKT-08`); confirmed in Pass 2 Neon-XHigh (N1) & resized from High to Medium with `WEIGHT_FLOOR` context from N3. *(Part of the systemic raw-`w * w` family alongside [MOD-09](#mod-09) and [MOD-30](#mod-30).)*
- **Kind / Builder:** `rheon.spec.pca`, `rheon.spec.dcc`, `rheon.spec.gmm`, `rheon.spec.dependence`, `rheon.spec.realized`, `rheon.spec.power_variation`, `rheon.spec.tdigest`, `rheon.spec.ddsketch`, `rheon.spec.online_bagging_*` / `online_boosting_classifier` (`PoolCalibrator`)
- **Severity:** Medium (resized from High post-N3: `WEIGHT_FLOOR = 1e-100` blocks direct `w <= 1e-162` at the Polars ingestion boundary; still publicly reachable via legal `w = 1e-100` + exponential decay / `label_clock` aging and in direct `rheon-core` callers)
- **Since:** `In 2.2.0`
- **Checked:** `read (0ab74ae5b)` (upstream `WEIGHT_FLOOR = 1e-100` and aged-weight lockout mechanism empirically verified in N3 Script 1 & 2)
- **Where:** `crates/rheon-core/src/streampca.rs:1074-1096`, `crates/rheon-core/src/dcc.rs:1126-1132`, `crates/rheon-core/src/cluster/gmm.rs:1295-1299, 1463, 1525`, `crates/rheon-core/src/dependence.rs:1059, 2212, 2303`, `crates/rheon-core/src/realized/series.rs:122, 320, 342, 380`, `crates/rheon-core/src/power_variation/series.rs:376-395, 433`, `crates/rheon-core/src/tdigest_model.rs:328, 504-514`, `crates/rheon-core/src/ddsketch_model.rs:626, 674, 706, 762`, `crates/rheon-core/src/ensemble/pool_calibrator.rs:334`
- **What happens:** Unlike `EwCov` (`KishSum`), `Deco` (`w2_share`), and `DistFit` (`kappa`), all nine listed modules square weights directly in raw `f64` (`w2 = lam * lam * self.w2 + w * w` or `w2 += w * w`). Whenever legal weights near `WEIGHT_FLOOR = 1e-100` decay below `1e-162` under `half_life` or `label_clock` aging (or are passed directly via `rheon-core`), `w * w` underflows to exact `0.0`, zeroing `n_kish` and permanently withholding outputs (or returning early in `PoolCalibrator::learn_with`, silently disabling ensemble calibration; `PoolCalibrator` also returns early on `w * w` overflow).
- **Evidence:** Direct source audit across all 9 modules at `0ab74ae5b`, coupled with N3's live verification of the identical aged-`w = 1e-100` mechanism on `tobit` ([MOD-09](#mod-09)).
- **A better answer:** Migrate all 9 modules (together with [MOD-09](#mod-09) and [MOD-30](#mod-30)) onto the single shared exponent-rescaled `sqsum::Squares` / `KishSum` primitive already proven in `EwCov` (`16` bytes, O(1), exact over the full normal `f64` range).

---

<a id="area-arm"></a>
## Time-series models: `ar`, `sarima`, `vector_ar`, `dynamic_factor`, `spectral` (ARM)

> **Area cross-references:** `sarima/est.rs` raw `w * w` underflow is tracked in [MOD-30](#mod-30). Pass 2 `N1-02` (`vector_ar(select="aic")` `NaN` noise-gate bypass) was **falsified live** in Shard N3, and Pass 1 `C2-26` (`spectral`) was falsified in Pass 2 N1 (see [Falsified claims](#falsified-model-claims)).

<a id="mod-34"></a>
### MOD-34: `dynamic_factor` `Stats::mstep` divides centered cross-moments by uncentered `S_ff` (attenuating loadings, `3.44x` worse MSE; root cause of `ARM-01`) + unbalanced-panel false Heywood precision hijack

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-02`, exact root cause of `ARM-01`); confirmed in Pass 2 Neon-XHigh (N1) & reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.dynamic_factor(...)`
- **Severity:** High
- **Since:** `After 2.2.0` (`crates/rheon-core/src/dynamic_factor.rs` absent in `v2.2.0`; introduced in `PLAN 808`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/dynamic_factor/em.rs:155, 204-221`, `crates/rheon-core/src/dynamic_factor/filter.rs:208-223`, `python/rheon/_spec_dynamic_factor.py:137-139, 205-209`
- **What happens:** (1) **Centered numerator / uncentered denominator attenuation (`ARM-01`):** With `fit_intercept = true`, `em.rs:206` forms centered cross-moments $c_i = Y_{i,f} - \bar{y}_i \rho_i S_f = (S_{ff} - \frac{1}{V} S_f S_f^\top)\Lambda_i + \dots$, yet `em.rs:155, 209` solves against **uncentered** $\rho_i S_{ff}$ and sets $\hat\mu_i = \bar{y}_i$ instead of $\bar{y}_i - \hat\Lambda_i^\top \bar{f}$. Even on a noiseless balanced panel ($\rho_i = 1, \varepsilon \equiv 0$), $\hat\lambda_i = (1 - \bar{f}^2 / \overline{f^2}) \lambda_i < \lambda_i$, systematically shrinking $\hat\Lambda \to 0$ on persistent or nonzero-mean factors while baking $+\Lambda_i^\top \bar{f}$ into $\hat\mu_i$. (2) **Unbalanced-panel false Heywood hijack:** When a late-joining independent noise series $y_i$ has nonzero mean over a sub-window where local $S_{f,i}$ disagrees in sign with global $S_f$, subtracting $\bar{y}_i \rho_i S_f$ creates a huge spurious $c_i$, drives $\hat\Lambda_i^\top c_i / V_i > \text{total}$, trips the Heywood floor `s2[i] = 1e-8 * total` (`em.rs:219`), and gives pure noise a $10^8\times$ precision weight in `filter::update` (`filter.rs:217`).
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, 4-series persistent factor $f_t = 0.98 f_{t-1} + \eta_t$ shifted by `+5.0`, `factors = 1, half_life = 60.0`, 600 rows, evaluated on rows `200..600`):
  - `dynamic_factor` 1-step MSE = **`3.611`** vs naive lag-1 persistence MSE = **`1.050`** (**`3.44x` worse** than trivial lag-1!).
- **A better answer:** Solve loadings against centered factor covariance $S_{ff} - \frac{1}{V} S_f S_f^\top$ with $\hat\mu_i = \bar{y}_i - \hat\Lambda_i^\top \bar{f}$, and store per-series observed factor mean $S_{f,i} \in \mathbb{R}^r$ (`8 n r` bytes) with Welford centered residual variance so unbalanced panels never mismatch global $S_f$ against subset $Y_{i,f}$.

<a id="mod-35"></a>
### MOD-35: `dynamic_factor` raw `E[Y^2] - E[Y]^2` catastrophic cancellation permanently withholds `start` (`0/500` at `1e8` offset) or silently drops high-offset series

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-03`); confirmed in Pass 2 Neon-XHigh (N1) & reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.dynamic_factor(...)`
- **Severity:** High
- **Since:** `After 2.2.0` (`PLAN 808`, absent in `v2.2.0`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/dynamic_factor/start.rs:321-330`, `crates/rheon-core/src/dynamic_factor/em.rs:212-221`, `crates/rheon-core/src/dynamic_factor/filter.rs:208`
- **What happens:** Both batch initialization (`start.rs:323`: `m2[i] / w[i] - mean * mean`) and online EM (`em.rs:213`: `self.y_sq[i] / vi - mean * mean`) compute series variance via the textbook unstable one-pass formula. When series carry a mean level $|\mu_i| \ge 10^8$ with unit-scale innovations ($\sigma_i \approx 1$), $\mu_i^2 = 10^{16}$ exceeds the 53-bit `f64` significand and wipes out $\sigma_i^2$ completely: `start` fails (`total <= 0.0`) and withholds 100% of predictions as `not_identified`, or online EM sets `s2[i] = 0.0` so `filter.rs:208` silently drops the series forever.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, 3-series AR(1) factor panel, 500 rows, `factors = 1, half_life = inf`):
  - Centered panel: **`served = 484/500`**.
  - Identical panel shifted by `+1e8`: **`served = 0/500`** (**`withheld_reason = "not_identified"`**).
- **A better answer:** Replace raw `y_sq` with decayed Welford / parallel-axis centered second moments $S_{yy,i} = \sum w_t (y_{i,t} - \bar{y}_i)^2$ and centered cross-products (zero additional state bytes, exact shift equivariance).

<a id="mod-36"></a>
### MOD-36: `dynamic_factor` Kalman measurement update ignores row `weight` (`w = 1e-50` identical to `w = 1.0`) and allocates ~15 `Vec`s per row

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-04`); confirmed in Pass 2 Neon-XHigh (N1) & reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.dynamic_factor(..., weight=...)`
- **Severity:** High
- **Since:** `After 2.2.0` (`PLAN 808`, absent in `v2.2.0`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/dynamic_factor.rs:621-686`, `crates/rheon-core/src/dynamic_factor/filter.rs:204-225`, `crates/rheon-core/src/dynamic_factor/em.rs:145-295`
- **What happens:** (1) In `dynamic_factor.rs:644-677`, `weight == 0.0` skips `filter::update`, whereas **any** `weight > 0.0` — even `weight = 1e-50` — updates the latent factor posterior in `filter::update` (`filter.rs:217`) with full unweighted measurement precision $1 / s_i^2$, ignoring `weight` completely. That produces an $O(1)$ jump discontinuity as $w \to 0^+$ and makes heterogeneous importance weights ineffective on filtered latent factors. (2) Every learned post-`start` row allocates ~15 fresh `Vec<f64>` temporaries inside `Stats::mstep` and `Rotation::new` (`em.rs:145-295`).
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, 200 unit-weight rows followed by outlier `[500, 500, 500]` at weight `w_out` and probe row):
  - `w_out = 0.0`: next-row `pred_y0 = -0.6226`.
  - **`w_out = 1e-50`**: next-row **`pred_y0 = +123.5546`** (**bit-identical to `w_out = 1.0 -> +123.5546`**!).
- **A better answer:** Scale measurement precision in `filter::update` by normalized row weight $\tilde{w}_t = w_t / \bar{w}$ (`own_size`, ensuring $\sigma_i^2 / \tilde{w}_t \to \infty$ smoothly as $w_t \to 0^+$ while keeping $\tilde{w}_t \equiv 1$ for constant weights), and move `mstep`/`Rotation` temporaries into a reusable `#[serde(skip)]` scratch struct.

<a id="mod-37"></a>
### MOD-37: `Sarima` estimated-mode regressor standardization (`spreads` and `Run::gate`) uses uncentered `E[x^2] - E[x]^2`, causing `1e9x` `se` inflation and `0/300` lockout

- **Pass attribution & IDs:** Found by Pass 2 Neon-XHigh (`N1-05`); reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.sarima(..., features=[...])` (estimated mode)
- **Severity:** High
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/sarima/est.rs:901`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/sarima/est.rs:1100-1152, 1277-1284, 1926-1938, 2158-2170`
- **What happens:** (1) In estimated-mode SARIMA with exogenous regressors, `spreads()` (`est.rs:1100-1127`) computes regressor variance via uncentered `m2 / sw - m * m`, falling back to `rms_x = (m2 / sw).sqrt()` whenever cancellation makes it `<= 0.0`. For a regressor with level offset `1e9` (e.g., index price or timestamp), $\operatorname{ulp}(10^{18}) = 128 \gg \sigma^2 = 1$, wiping out variance on ~66% of seeds, inflating `spread` by $10^9\times$ and `se` by $10^9\times$, and locking SARIMA permanently out of serving. The identical uncentered `(sq - mean * mean)` executes per row inside decayed `Run::gate` (`est.rs:1931`), and `ols()` (`est.rs:1132`) forms uncentered normal equations. (2) Secondary defect in `Est::buffer` (`est.rs:2158-2170`): sliding buffer eviction subtracts `self.sw -= wt; self.sw2 -= wt * wt` without compensation, and `scale_down` clamps weights to `f64::from_bits(1)` without updating `sw`/`sw2`, leaving permanent cancellation drift in `kish()` after heavy weights exit.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 1, `sarima("s", targets=["y"], features=["x"], order=(1, 0, 0), clock="t", gap_cap=10.0, half_life=inf)`, 300 rows `y = 0.5 * x_c + 0.2 * eps`):
  - Centered `x`: **`served = 192/300`** (`last_reason = None`).
  - Offset `x + 1e9`: **`served = 0/300`** (**`last_reason = "not_converged"`** — 100% lockout!).
- **A better answer:** Compute two-pass weighted centered variance $\frac{1}{W} \sum w_i (x_i - \bar{x})^2$ in `spreads()` and center regressors before `ols()`; replace uncentered `sq - mean * mean` in `Run::gate` with West/Welford exponentially weighted centered variance; and recompute `w_max`-scaled `(sw, sw2)` cleanly on buffer eviction / `scale_down`.

<a id="mod-38"></a>
### MOD-38: `ar(spacing=...)` and `sarima` sub-slot steps (`d_clock < 0.5 * spacing`) zero `self.pos` while advancing a full lag slot, plus direct `weight = 0.0` `NaN` hole injection

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-17`); confirmed in Pass 2 Neon-XHigh (N1).
- **Kind / Builder:** `rheon.spec.ar(..., spacing=...)`, `rheon.spec.sarima(..., spacing=...)`
- **Severity:** Medium
- **Since:** `In 2.2.0`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/ar.rs:899-916, 1146-1197`, `crates/rheon-core/src/sarima.rs:1060-1071, 1293-1334`
- **What happens:** (1) When `total = self.pos + d_clock < 0.5 * spacing` (bursty ticks or duplicate timestamps), `skipped(d_clock)` returns `0` missing slots **and resets `self.pos = 0.0`**, while the caller still pushes the tick as **one full discrete lag slot** into the lag ring. Ten ticks arriving `0.1 * spacing` apart (`1.0 * spacing` true clock time) shift the ring by 10 slots (`10 * spacing`), permanently drifting AR and seasonal SARIMA phase alignment. (2) Calling `OnlineModel::step_row_into` directly in `rheon-core` with `weight == 0.0` and `d_clock >= 1.5 * spacing` mutates `self.pos` and injects `NaN` holes into the lag ring (violating Hard Rule 9 at the core trait boundary).
- **Evidence:** Direct source audit of `ar.rs:899-916, 1146-1197` and `sarima.rs:1060-1071, 1293-1334` at `0ab74ae5b`.
- **A better answer:** Preserve `self.pos` across sub-slot arrivals (coalescing or rejecting sub-grid ticks without advancing the discrete lag index until `total >= 0.5 * spacing`), and exit after read-only `predict` inside `step_row_into` whenever `weight == 0.0`.

---

<a id="area-chg"></a>
## Change points, regimes, and drift detectors (CHG)

> **Area cross-references:** `breaks` missing `hold_row_age` and unrefused `bocpd(hazard=None)` under `label_clock` are in [MOD-21](#mod-21). `bocpd::scale_settled` core-only `w * w` underflow is in [MOD-30](#mod-30). Bank-level late `label_clock` interactions with `drift_action="flag"` (`adwin`, `kswin`, `ddm`), `EwAutoCorr`, and `selection::fold` (`C3-01`) are tracked in [CC-12](CROSS-CUTTING.md#cc-12).

<a id="mod-39"></a>
### MOD-39: `hmm` Markov-switching regression (`PLAN 806`): unshifted AR lags & feature `RSS` cancellation, intercept ridge shrinkage, unscaled priors, and `w -> 0+` posterior jump

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-05`); confirmed in Pass 2 Neon-XHigh (N1).
- **Kind / Builder:** `rheon.spec.hmm(..., targets=[...], order=...)` (Markov-switching regression, `PLAN 806`)
- **Severity:** High
- **Since:** `After 2.2.0` (`crates/rheon-core/src/hmm/switching.rs` absent in `v2.2.0`; introduced in `PLAN 806`)
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/hmm/switching.rs:286, 321, 397, 419, 437-460, 888-949, 1011`
- **What happens:** Four compounding defects exist in Markov-switching `hmm`:
  1. **Catastrophic cancellation on high-offset AR lags or features (`switching.rs:286, 321, 448, 1011`):** `step_switching` shifts only the dependent variable $\tilde{y}_t = y_t - y_0$, while `regressors()` pushes raw unshifted lags $y_{t-1}, \dots, y_{t-p}$ and raw features $x_t$ into $z_t = [1, x_t, y_{t-1}, \dots, y_{t-p}]$. At level $10^8$, both Cholesky Schur complements (`switching.rs:321`) and `RSS = c - 2 beta' b + beta' G beta` (`switching.rs:448`) cancel all 16 digits of `f64`, collapsing regime variances to their floor.
  2. **Intercept ridge shrinkage (`switching.rs:397, 419`):** `MStep::solve` adds `self.ridge` (`precision_prior`) to every diagonal slot `0..p`, **including slot `0` (the intercept)**, pulling regime intercepts toward the arbitrary first observation `y0` and breaking shift equivariance.
  3. **Weight-scale non-invariance (`switching.rs:397, 452`):** Unscaled `self.ridge` and `p0 = prior_rows` are added directly to raw weighted $G$ and `(rss, n)`; rescaling weights by $10^{-6}$ pins slopes and variances `> 99.9%` to the seed prior.
  4. **`weight -> 0+` posterior jump (`switching.rs:888, 946`):** `weight == 0.0` skips filter updates and lag pushes, whereas `weight = 1e-300` executes a full unit-weight Bayesian likelihood update and pushes $y_t$ into the AR lag ring.
- **Evidence:** Direct source audit of `hmm/switching.rs:286-1011` at `0ab74ae5b`.
- **A better answer:** Center both AR lags (`y_{t-j} - y_0` / Welford regime-centered co-moments) and features in standardized coordinates; exclude the intercept from ridge regularization; scale `precision_prior` and `prior_rows` by mean row weight `own_size`; and temper filter log-likelihoods by normalized weight $\tilde{w}_t = w_t / \bar{w}$.

<a id="mod-40"></a>
### MOD-40: `breaks/factor.rs` permanent first-row `w_ref` latch overflows `wn^5` on unit rows, freezing the HAC factor and flipping `cusum` sign

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-07`); confirmed in Pass 2 Neon-XHigh (N1) & resized in live run (N3, clarifying that `cusum` keeps emitting with a frozen/overflowed HAC factor flipping sign rather than nulling).
- **Kind / Builder:** `rheon.spec.ewridge(..., emit_breaks=True, horizon_rows=...)` / `rheon.spec.breaks(..., methods=["cusum", "cusum_sq"])`
- **Severity:** High
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/breaks.rs:166` already latches `w_ref` permanently; `breaks/factor.rs` already present in `v2.2.0`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/breaks.rs:579-645`, `crates/rheon-core/src/breaks/factor.rs:274-318`
- **What happens:** `Breaks::fold_factor` (`breaks.rs:603-618`) latches `self.w_ref[g] = pow2_ref(w)` permanently on the **first** positive weight seen and never re-anchors it. If opening rows carry a legal small weight (e.g., `w = 1e-75 >> WEIGHT_FLOOR = 1e-100`, such as a warm-up taper or aged weight) and later rows carry unit weight `w = 1.0`, then `wn = 1.0 / w_ref ≈ 1.8e75` and `wn^5 ≈ 1.9e376` overflows `f64::MAX` to `+inf` at `factor.rs:291` (`s[9] += w5`). `factor::fold` detects `!is_finite()`, rolls back `s`, and rejects **every subsequent unit-weight row forever**, freezing the recursive variance factor `c_t` and corrupting emitted `cusum`/`cusum_sq` statistics (and flipping sign). Separately, `self.geo` (`breaks.rs:640`) increments by `1.0` on every `w > 0` until `self.weighted` flips.
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 2, `ewridge(..., half_life=50.0, weight="w", emit_breaks=True, breaks_half_life=50.0, horizon_rows=5)`, 500 correlated-error rows):
  - `unit_all` (`w = 1.0` throughout): `w_ref = 1.000e+00`, **`last_cusum = -0.13815`**.
  - `first250_1e-75` (`w = 1e-75` for 250 rows, then `w = 1.0` for 250 rows — all legal weights): `w_ref = 5.527e-76`, **`last_cusum = +0.18187`** (emits corrupted statistic with flipped sign `-0.138 -> +0.182` rather than withholding!).
- **A better answer:** Dynamically re-anchor `w_ref[g]` by a power-of-two shift $2^m$ whenever `wn` exits $[2^{-32}, 2^{32}]$, rescaling homogeneous degree-$q_k$ moments $s_k$ ($q_k \in \{1..5\}$) exactly by $2^{-m q_k}$ (lossless IEEE-754 exponent shift).

<a id="mod-41"></a>
### MOD-41: `hmm` adds unscaled `transition_prior` directly to raw weighted transition counts, breaking weight-scale invariance (`CHG-04`)

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-22` Part 2); refined in Pass 2 Neon-XHigh (N1, falsifying Part 1 on `cluster/gmm.rs` while confirming `hmm.rs` Part 2).
- **Kind / Builder:** `rheon.spec.hmm(..., weight=...)`
- **Severity:** Medium
- **Since:** `In 2.2.0`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/hmm.rs:163, 352, 1372`
- **What happens:** `Hmm` adds unscaled `self.cfg.transition_prior` (default `1e-2` pseudo-counts) directly to raw weighted transition expectations $\sum_t w_t \xi_t(i, j)$. Uniformly scaling all row weights by $c = 10^{-5}$ over 500 rows makes total transition weight $5 \times 10^{-3} < 10^{-2}$, pulling the learned transition matrix $A_{ij}$ strongly toward uniform $1/K$ and breaking weight-scale invariance (`CHG-04`).
- **Evidence:** Direct source audit of `hmm.rs:163, 352, 1372` at `0ab74ae5b` (confirmed in Pass 2 N1; see [Falsified claims](#falsified-model-claims) for why the `cluster/gmm.rs` part of Pass 1 `C2-22` was cleared).
- **A better answer:** Multiply `transition_prior` by the stream's mean row weight `own_size` ($\bar{w} = \sum \lambda^a w / \sum \lambda^a$), preserving bit-exact parity on unweighted `{0, 1}` streams while restoring exact $w_t \mapsto c w_t$ invariance.

<a id="mod-42"></a>
### MOD-42: `drift::PageHinkley` updates `mean` unweighted per row while scaling cumulative sum increments by `d_clock`, firing false alarms after idle gaps

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-23`); confirmed in Pass 2 Neon-XHigh (N1).
- **Kind / Builder:** Any spec with `emit_drift=True, drift_kind="page_hinkley"` and irregular `clock`
- **Severity:** Medium
- **Since:** `In 2.2.0`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/drift.rs:139-156`
- **What happens:** `PageHinkley::update(x, d_clock)` updates the running baseline mean unweighted per row ($\bar{x}_n = \bar{x}_{n-1} + (x_n - \bar{x}_{n-1}) / n$) while multiplying the cumulative sum increment by elapsed clock ($M_n = M_{n-1} + d_{\text{clock}, n} (x_n - \bar{x}_n - \delta)$). After bursty ticks (`d_clock = 0.01`) followed by a quiet interval (`d_clock = 2000`), a single normal $+0.05\sigma$ fluctuation adds `2000 * 0.0445 = +89.0 > threshold (50.0)` in one step, firing a false drift alarm/reset.
- **Evidence:** Direct source & analytical proof on `drift.rs:139-156` at `0ab74ae5b`.
- **A better answer:** Keep `PageHinkley` consistently in discrete observation-count units (unit weight `1.0` in both $\bar{x}_n$ and $M_n$), or weight both $\bar{x}_n$ and threshold normalization consistently by elapsed clock.

<a id="mod-43"></a>
### MOD-43: `breaks::TwinFit::wald` executes `~(32/3) k^3` dense Cholesky inversions and matmuls on every row (`SPD-03`)

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-25`, exact flop attribution of `SPD-03`); confirmed in Pass 2 Neon-XHigh (N1).
- **Kind / Builder:** `rheon.spec.breaks(..., methods=["chow", "sup_wald"])` / `emit_breaks=True`
- **Severity:** Medium (Performance / algorithmic complexity)
- **Since:** `In 2.2.0`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/breaks.rs:1805-1995`
- **What happens:** Although `breaks` maintains its Gram matrices incrementally in $O(k^2)$ per row, `TwinFit::wald` runs 3 dense $k \times k$ Cholesky factorizations ($\frac{1}{2} k^3$), 2 explicit $k \times k$ matrix inversions ($\frac{4}{3} k^3$), and ~4.5 dense $k \times k$ matrix multiplications ($\approx 9 k^3$) — totaling $\approx \frac{32}{3} k^3$ flops **on every single row** (explaining `SPD-03`'s `~24 µs/row` at $k = 20$ and `1.2 ms/row` at $k = 100$).
- **Evidence:** Direct algorithmic audit of `breaks.rs:1805-1995` at `0ab74ae5b`.
- **A better answer:** Maintain rank-1 decayed Sherman-Morrison inverse factors $R_i^{-1}$ in $O(k^2)$ per row (with periodic conditioning refactor), solve $(V_1 + V_2) u = \Delta\hat\beta$ via triangular solves without explicit matrix inversions, and support a cadence option for wide `sup_wald` sweeps.

<a id="mod-44"></a>
### MOD-44: `bocpd` `map_run_length` truncation pile-up at `max_run_length` and bounded `log_evidence` drift

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-20`); refined & resized from Medium to Low in Pass 2 Neon-XHigh (N1, falsifying the `ln(1 + z^2 / nu)` precision sub-claim).
- **Kind / Builder:** `rheon.spec.bocpd(..., max_run_length=...)`
- **Severity:** Low (resized from Medium in Pass 2 N1: `bocpd.rs:4259, 4373` already uses `.ln_1p()`, leaving bounded truncation pile-up and `log_evidence` drift as standard bounded-support artifacts)
- **Since:** `In 2.2.0`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/bocpd.rs:515-610, 740-835`
- **What happens:** When a stationary regime exceeds `max_run_length` ($R_{\max}$, default `256`), mass exiting the top bin merges into `r = R_max`, accumulating the entire tail probability $\sum_{r \ge R_{\max}} P(r_t = r) \approx e^{-H R_{\max}}$ (`0.774` at `hazard = 1/1000`) into a single slot. After a moderate changepoint, a new interior run $r' \in [1, 50]$ with posterior mass `0.45` dominates every individual old run ($< 0.001$ each) yet loses `argmax` to the merged tail bin (`0.55`), delaying `map_run_length` switching. Long streams also accumulate minor floating-point drift in unbounded running `log_evidence`.
- **Evidence:** Direct source audit of `bocpd.rs:515-610, 740-835` at `0ab74ae5b` (and confirmation of `.ln_1p()` at `bocpd.rs:4259, 4373`).
- **A better answer:** Compare interior single-run probabilities $P(r_t = r)$ against the estimated peak point density inside the truncated tail ($\approx H \cdot P(r_t \ge R_{\max})$) when selecting `map_run_length`, rather than against the summed tail probability.

<a id="mod-45"></a>
### MOD-45: `corrchange(kind="window", n_perm > 0)` omits row weights from `self.ring`, ignoring weights in `permutation_crit`

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-21` Part 2); refined & resized from Medium to Low in Pass 2 Neon-XHigh (N1, falsifying Part 1 on nonexistent `change_action` / monitor freeze).
- **Kind / Builder:** `rheon.spec.corrchange(..., kind="window", n_perm=..., weight=...)`
- **Severity:** Low (resized from Medium in Pass 2 N1 after clearing Part 1)
- **Since:** `In 2.2.0`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/corrchange.rs:3097-3150, 3643-3691`
- **What happens:** In `corrchange(kind="window")` with permutation critical values (`n_perm > 0`), `self.ring` (`corrchange.rs:3643-3691`) never stores per-row weights; `permutation_crit` (`corrchange.rs:3097-3150`) shuffles unweighted observations across the split boundary, ignoring heterogeneous row weights apart from `weight > 0.0` gating and `n_eff`.
- **Evidence:** Direct source audit of `corrchange.rs:3097-3150, 3643-3691` at `0ab74ae5b`.
- **A better answer:** Store row weights alongside observations in `self.ring` when `n_perm > 0` and compute weighted split statistics inside `permutation_crit` (gating permutations on half-window Kish $n_{\text{eff}}$).

---

<a id="area-inf"></a>
## Inference: standard errors, intervals, and calibration (INF)

> **Area cross-references:** `Sandwich::Cover` raw `w * w` underflow is in [MOD-09](#mod-09); non-clocked `Calibration` `LagRing` settlement ordering is in [MOD-16](#mod-16); `Calibration::Coverage::w2` raw `w * w` underflow is in [MOD-30](#mod-30). Cross-cutting inference bugs — direct-API ring monotonicity ([CC-14](CROSS-CUTTING.md#cc-14), ModelBank crash falsified), `ConformalPRing` `Rows(max_n)` + `label_clock` eviction ([CC-16](CROSS-CUTTING.md#cc-16)), `giacomini_white` EW 0%-power trap ([CC-25](CROSS-CUTTING.md#cc-25)), `diebold_mariano` HLN-on-Bartlett mismatch ([CC-27](CROSS-CUTTING.md#cc-27)), and `rheon.gram.coef_stats` `se == 0.0` ([CC-26](CROSS-CUTTING.md#cc-26)) — are tracked in [CROSS-CUTTING.md](CROSS-CUTTING.md).

<a id="mod-46"></a>
### MOD-46: `label_clock` `ClockHac`, `ClockCoverageHac`, `ClockKernel`, and `ClockBuckets` stamp residuals with settlement or trigger time instead of forecast origin, inflating Wald by `1.580x`

- **Pass attribution & IDs:** Found by Pass 2 Neon-XHigh (`N1-03`, isolating the real bank-level econometric defect after falsifying Pass 1 `C1-02`'s `ModelBank.load()` crash claim); reproduced in live run (N3).
- **Kind / Builder:** Any spec with `clock=...`, `label_clock=...`, `horizon_span=...`, and `emit_calibration=True` / `emit_robust_se=True` / `emit_breaks=True` / `emit_specification=True`.
- **Severity:** High
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-polars/src/stream/label_delay.rs:1148-1220`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-polars/src/stream/label_delay.rs:1221-1255`, `crates/rheon-core/src/calibration/clock_hac.rs:356-360, 448, 488, 815`, `crates/rheon-core/src/clock_kernel.rs:377, 403, 436`
- **What happens:** In `release_labels_at` (`label_delay.rs:1239-1250`), when delayed labels settle under `label_clock`, `plan.stamp` / `plan.elapsed` are set to `adv.stamp` / `adv.elapsed_stamp` (the **settlement time** `row.label`) when `by_row.is_none()`, or to `read_at` / `read_elapsed` (the **trigger time** of whichever later row released the batch) when `by_row.is_some()` (windowed models) — never the forecast origin `row.stamp` / `row.arrived`. Because `ClockHac` / `ClockKernel` weight residual pairs by Bartlett kernel $(1 - |\Delta \text{stamp}| / B)_+$, variable-horizon forecasts issued simultaneously at $t_1 = t_2$ whose labels settle $49$ units apart ($> B = 10$) receive kernel weight **`0.0`** despite 100% overlapping forecast intervals (severely underestimating HAC variance and inflating Wald test statistics), while forecasts issued far apart that settle together receive spurious weight **`1.0`** (and under `by_row.is_some()`, all labels released by one tick collapse to lag 0).
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 1, `ewridge(..., fit_intercept=False, clock="t", label_clock="label_t", gap_cap=100.0, half_life=inf, emit_calibration=True, calibration_half_life=inf, horizon_span=10.0)`, 1,000 paired rows sharing identical origin `t` and identical shock `u`):
  - Same settlement (`+1, +1`): `icept = 0.2823`, `slope = 1.0125`, **`wald = 254.51`**.
  - Staggered settlement (`+1, +50`, identical data & slopes `1.0127`): **`wald = 402.23`** — **`1.580x` Wald inflation** (implied HAC standard error shrunk to **`0.795x`** of true!).
- **A better answer:** Carry both `(origin_i, settle_i)` into clock-based HAC/kernel rings, compute symmetric distance `|t_i - t_j|` (or exact interval-overlap kernel $\mathbb{I}[t_j < s_i \land t_i < s_j] \cdot \min(1, (\min(s_i, s_j) - \max(t_i, t_j)) / \min(s_i - t_i, s_j - t_j))$), insert in sorted origin order, and evict only against `oldest_open_origin - bandwidth` (simultaneously fixing direct-API `C1-02` monotonicity).

---

<a id="area-skt"></a>
## Sketches, window operators, isotonic, and clustering (SKT)

> **Area cross-references:** `gmm` even/odd interleaved split in `PLAN 907` is in [MOD-29](#mod-29); `tdigest`, `ddsketch`, and `gmm` raw `w * w` underflow are in [MOD-33](#mod-33); `ewm_profile` issues are in [CC-29](CROSS-CUTTING.md#cc-29) and [CC-24](CROSS-CUTTING.md#cc-24).

<a id="mod-47"></a>
### MOD-47: `Isotonic` with decay derives its forward scale from summed `f64` clock `origin - own()`, permanently freezing PAVA decay after large clock jumps (`t = 1e17`)

- **Pass attribution & IDs:** Found by Pass 2 Neon-XHigh (`N1-07`); reproduced in live run (N3).
- **Kind / Builder:** `rheon.spec.isotonic(..., clock=..., half_life=...)`
- **Severity:** High
- **Since:** `In 2.2.0` (verified `v2.2.0:crates/rheon-core/src/isotonic.rs:671`)
- **Checked:** `run (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/isotonic.rs:654-672`
- **What happens:** Unlike `Hawkes`, `TDigestModel`, `Garch`, and `Sarima` (which maintain a multiplicative forward scale `g /= f` immune to `f64` clock magnitude), `Isotonic::scale_now` (`isotonic.rs:664-672`) computes the forward pool weight multiplier from the accumulated `f64` clock sum via `decay.factor(self.clock.origin - self.clock.own())`. After any large clock jump (e.g., `t = 1e17`, or accumulated clock exceeding $2^{53} \cdot \Delta t$), $\operatorname{ulp}(10^{17}) = 16.0$, so every subsequent unit tick satisfies $\operatorname{fl}(10^{17} + 1.0) = 10^{17}$. Consequently, `origin - own == 0.0` and `scale_now() == 1.0` **forever**: PAVA pool weights stop decaying completely (reverting permanently to unweighted/undecayed averaging), while `w_sum` and `t.weight` (which decay multiplicatively at `isotonic.rs:658`) keep decaying normally — causing internal PAVA pools and reported `weight_sum` to diverge arbitrarily!
- **Evidence:** Live `0ab74ae5b` verification (Shard N3 Script 1, `isotonic` with `half_life = 5.0`, 100 post-gap rows at `y = 0.0` followed by 100 post-gap rows at `y = 10.0` at `x = 1.0`):
  - Normal clock (`t ~ 1e3`): **`pred_y = 9.999989`**, `weight_sum = 7.7250`.
  - Big clock jump (`t = 1e17`): **`pred_y = 4.950000`** (zero PAVA decay — plain 50/50 average of `0` and `10`!), while `weight_sum` still reads `7.7250`.
- **A better answer:** Replace `decay.factor(origin - own)` with a multiplicative forward scale `forward_scale /= f` paired with exact power-of-two periodic pool weight halving (`ldexp` / exponent shift whenever `forward_scale >= 2^512`, matching `tdigest_model.rs:321-354`), completely eliminating dependence on accumulated `f64` clock sums.

<a id="mod-48"></a>
### MOD-48: Row-counted `window_rows` buffers in `Knn`, `Isotonic`, and `Expectile` ignore `label_clock` arrival stamps, appending stale late rows at the newest tail

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C1-12`); confirmed in Pass 2 Neon-XHigh (N1). *(Cross-referenced from [GRA](#area-gra) for `knn` and [ROB](#area-rob) for `expectile`; parallel to `ConformalPRing` [CC-16](CROSS-CUTTING.md#cc-16).)*
- **Kind / Builder:** `rheon.spec.knn_regressor(...)`, `rheon.spec.knn_classifier(...)`, `rheon.spec.isotonic(...)`, `rheon.spec.expectile(...)` with `window_rows=...` and `label_clock=...`
- **Severity:** Medium
- **Since:** `In 2.2.0` (`Isotonic` and `Expectile` in `2.2.0`; `Knn` introduced post-`2.2.0`)
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/knn.rs:8-11`, `crates/rheon-core/src/knn/window.rs:514-560`, `crates/rheon-core/src/isotonic.rs:1045-1070`, `crates/rheon-core/src/expectile.rs:2900-2960`
- **What happens:** Despite `knn.rs:8-11` explicitly documenting that a delayed `label_clock` row *"sits among the rows of its time and leaves by it"*, row-counted `window_rows` rings (including `Knn`'s default `window_rows = 50`) drop `stamp` and append late rows at the **newest tail** (`at = self.len()`). An ancient straggler from `t = 0` settling at `t = 100` therefore evicts a genuinely newer row from `t = 51` and persists in the window for the next 49 arrivals. The exact same tail-append eviction occurs in `Isotonic` (`isotonic.rs:1052`) and `Expectile` (`expectile.rs:2905`).
- **Evidence:** Direct source audit of `knn/window.rs:514-560`, `isotonic.rs:1045-1070`, and `expectile.rs:2900-2960` at `0ab74ae5b`.
- **A better answer:** Store arrival `stamp` on `window_rows` entries as well: binary-search the insertion slot by `stamp`, drop already-expired stragglers (`stamp < ring[0].stamp` when full) before evicting `ring[0]`, and evict oldest-by-stamp only when the new row belongs inside the current top-`W` window.

<a id="mod-49"></a>
### MOD-49: `KnnCfg::fixed_bytes` and `IsotonicCfg::fixed_bytes` call layout-dependent `std::mem::size_of` inside `restore()` validation (+ `Isotonic::from_merged` omits `fixed_bytes()`)

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C1-13`); confirmed in Pass 2 Neon-XHigh (N1, adding `Isotonic::from_merged` cap omission from `N1-07`). *(Cross-referenced from [GRA](#area-gra) for `knn`.)*
- **Kind / Builder:** `rheon.spec.knn_regressor(...)`, `rheon.spec.knn_classifier(...)`, `rheon.spec.isotonic(...)` near `max_state_bytes`
- **Severity:** Medium
- **Since:** `In 2.2.0` (`Isotonic` in `2.2.0`; `Knn` introduced post-`2.2.0`)
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/knn.rs:303-312, 470-485`, `crates/rheon-core/src/isotonic.rs:202-211, 514-518, 1110-1130`
- **What happens:** (1) Both `Knn::restore` and `Isotonic::restore` call `cfg.validate()`, which compares `max_state_bytes` against `fixed_bytes()` computed via compiler- and architecture-dependent `std::mem::size_of::<...>()` (known portability hazard `M19-7`). Any 8-byte layout shift across rustc versions, architectures, or `#[serde(skip)]` scratch additions causes `ModelBank.load()` to fail with `InvalidConfig` on valid saved states near the cap. (2) Separately, `Isotonic::from_merged` (`isotonic.rs:514-518`) checks `total_pts * 40 > cap` while omitting `self.cfg.fixed_bytes()`, allowing a merged state to exceed `cap` and fail subsequent `restore()`.
- **Evidence:** Direct source audit of `knn.rs:303-312, 470-485` and `isotonic.rs:202-211, 514-518, 1110-1130` at `0ab74ae5b`.
- **A better answer:** Replace `std::mem::size_of` in both `fixed_bytes()` methods with explicit target-independent `const FIXED_BYTES: u64` constants (matching `CLOCK_HAC_FIXED_BYTES` / `Expectile::FIXED_BYTES`), and include `fixed_bytes().saturating_add(...)` in `Isotonic::from_merged`.

<a id="mod-50"></a>
### MOD-50: `psquared` repeated linear fallback bias on tied point masses and unweighted marker updates

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-28`); confirmed in Pass 2 Neon-XHigh (N1).
- **Kind / Builder:** Internal `rheon_core::psquared::PSquared` estimator
- **Severity:** Low
- **Since:** `In 2.2.0`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/psquared.rs:95-175`
- **What happens:** Jain & Chlamtac's 5-marker $P^2$ update assumes strictly separated marker heights $q_0 < \dots < q_4$ with unweighted integer positions $n_i$. On streams with heavy discrete ties (e.g. `85%` zeros + `15%` positive tail), adjacent markers collide (`q_i == q_{i+1}`), repeatedly forcing parabolic interpolation outside `(q_{i-1}, q_{i+1})` into unit-step linear fallbacks that bias upper tail quantiles (`p = 0.95, 0.99`) by `> 30%`; `PSquared` also omits fractional row weights.
- **Evidence:** Direct source audit of `psquared.rs:95-175` at `0ab74ae5b`.
- **A better answer:** Document `PSquared` strictly as an unweighted continuous-distribution internal primitive and route discrete/weighted quantile estimation to `TDigest` or `SignedEwQuantile` (after fixing [MOD-05](#mod-05)).

<a id="mod-51"></a>
### MOD-51: `ddsketch_model` per-row multiplicative `s.decay(f)` causes subnormal bucket eviction under long short-`half_life` streams

- **Pass attribution & IDs:** Found by Pass 1 Carbon-High (`C2-29`); refined in Pass 2 Neon-XHigh (N1, clearing `tdigest_model` which already uses exact power-of-two `halve_weights(k)`).
- **Kind / Builder:** `rheon.spec.ddsketch(..., half_life=...)`
- **Severity:** Low
- **Since:** `In 2.2.0`
- **Checked:** `read (0ab74ae5b)`
- **Where:** `crates/rheon-core/src/ddsketch_model.rs:613-628`, `crates/rheon-core/src/ddsketch.rs:981` (contrast exact `tdigest_model.rs:321-354` / `tdigest.rs:255-274`)
- **What happens:** While `TDigestModel` already avoids multiplicative mantissa drift via exact power-of-two forward-decay `halve_weights(k)`, `DdSketchModel` (`ddsketch_model.rs:613-628`) multiplies every bucket by `f = decay.factor(d_clock)` on every row via `s.decay(f)` (`ddsketch.rs:981`), accumulating minor rounding drift and subnormal bucket eviction on long streams with short `half_life` (in addition to raw `target_w2 *= f * f` underflow tracked in [MOD-33](#mod-33)).
- **Evidence:** Source comparison of `ddsketch_model.rs:613-628` vs `tdigest_model.rs:321-354` at `0ab74ae5b` (Pass 2 N1).
- **A better answer:** Adopt `TDigestModel`'s forward-decay multiplicative scale + exact power-of-two `halve_weights(k)` rescaling inside `DdSketchModel`, eliminating per-row bucket loops and subnormal drift simultaneously.

---

<a id="standing-2026-12-23"></a>
## Standing status of the 2026-12-23 model findings at `0ab74ae5b`

Between `bf97942` (reviewed in `origin/docs/review-2026-12-23`) and `0ab74ae5b` (30 commits), **`0` of the `92` model findings** in `review-2026-12-23/MODELS.md` (`29` High, `43` Medium, `20` Low) were fixed in runtime code. The only two runtime model/bank changes in `bf97942..0ab74ae5b` were `PLAN 886` (bounded `ewridge` noise gate under `prior_from`) and `PLAN 885` (`label_clock` step/age weighting in `Conformal` and `Glm`), neither of which closed any `2026-12-23` model finding; the remaining commits were `#[cfg(test)]` tests (`PLAN 546`), a Windows `mutants_ledger.py` CRLF fix (`PLAN 592`), and design notes (`PLAN 888, 889, 900–910`).

### Live re-verification of headline standing `2026-12-23` defects at `0ab74ae5b` (Shard N3 Script 3)

All 6 headline standing defects from `2026-12-23` reproduce at full severity on the live `0ab74ae5b` wheel (measured in standard-error `SE` units):

| Standing ID | Model / Defect | `Since` | `PLAN` Coverage at `0ab74ae5b` | Live `0ab74ae5b` Verification (Shard N3 Script 3) |
|---|---|---|---|---|
| **`SLV-01`** | `rls` default `delta = 1` in raw units collapses small-scale slopes | `In 2.2.0` | `PLAN 906` (stub; no per-model design yet) | `x ~ 1e-4, y ~ 100 + 1e4*x + N(0, 0.05^2)`: **tail RMSE = `22.93 SE`**, `coef = [99.8324, 0.0551]` vs true `[100.0, 10000.0]` (`~1.8e5x` attenuation) |
| **`SLV-02`** | `lasso` default `max_iter = 100` fails on correlated opposite-slope design | `In 2.2.0` | `PLAN 908` (stub) | `k = 20, rho = 0.90`, ramp `beta`, `p = 0.01`: `RMSE(100) = 1.0044` vs `RMSE(10000) = 0.9912`, **`max|d_beta| = 3.96 SE`** |
| **`FLT-01`** | `holt` with trend runs away on uneven Poisson clock steps | `In 2.2.0` | `PLAN 908` (stub) | `N = 2000` Poisson `dt` (`sigma = 1.0`): **RMSE = `75.80 SE`**, **`max|err| = 777.01 SE`** |
| **`GRA-01`** | `sgd` rare logistic memory dilation (`p ~ 0.01`) | `In 2.2.0` | `PLAN 906` (stub) | `p ~ 0.01`, `15` half-lives fed: `coef = [-2.548, 0.216]` vs true `[-4.600, 1.500]` |
| **`GRA-02`** | `sgd` sign-loss (`quantile(0.5)`) scale non-equivariance | `In 2.2.0` | `PLAN 906` (stub) | `scale = 1e-4`: **tail RMSE = `65.82 SE`** (`slope = 0.00653` vs `0.0002`); `scale = 100`: **tail RMSE = `2.21 SE`** (`slope = 10.43` vs `200.0`) |
| **`ROB-01`** | `quantile(0.99)` steady-state OLS fallback pulls tail toward mean | **`After 2.2.0`** | **OMITTED from `PLAN 900–909`!** ([CC-31](CROSS-CUTTING.md#cc-31)) | `hl = 50`: steady breach **`3.30%` (`+16.3 SE` vs `1.00%`)**; `hl = 100`: steady breach **`2.12%` (`+8.0 SE`)** |
| **`ROB-02`** | `quantile(0.99)` warm-up / pre-refit rows 80–159 under-coverage | `In 2.2.0` | **OMITTED from `PLAN 900–909`!** (`PLAN 889` covers `< 2k` rows only, see [MOD-06](#mod-06)) | 100 groups: rows `80..159` breach **`8.24%` (`+27.5 SE` vs `~3%` exact)**; post-500 `1.11%` |

### `PLAN 900–909` coverage map across all 92 standing `2026-12-23` model findings

| Standing Severity | Total in `2026-12-23/MODELS.md` | Fixed at `0ab74ae5b` | Explicitly Scheduled in `PLAN 900–908` | Unscheduled / Omitted or Generic `PLAN 909` Only | Critical Design / Blocker Status |
|---|---:|---:|---:|---:|---|
| **High** (`8` `After 2.2.0`, `21` `In 2.2.0`) | **29** | **0** | **27** (`900`: `GLX-01`; `901`: `FLT-02`; `902`: `GRA-05`; `903`: `FRS-01/02`; `904`: `CLS-01`; `905`: `ARM-01`; `906`: `SLV-01, GRA-01/02, CHG-02, SKT-02`; `907`: `GRA-04, GAR-01..05, ARM-02/03, SKT-01`; `908`: `SLV-02, FLT-01, CLS-02, MOM-01, CHG-01, INF-01`) | **2 OMITTED COMPLETELY: `ROB-01` (`After 2.2.0` regression!) & `ROB-02`** | `PLAN 901` ([MOD-02](#mod-02)), `PLAN 904` ([MOD-11](#mod-11)), and `PLAN 907` ([MOD-29](#mod-29)) have committed design flaws; `ROB-01`/`ROB-02` omission is tracked as High blocker [CC-31](CROSS-CUTTING.md#cc-31) |
| **Medium** | **43** | **0** | **10** (`903`: `FRS-03`; `906`: `SLV-03, CLS-03, GRA-03/06, FRS-08, SKT-04`; `907`: `GAR-06, MOM-04, ARM-06`) | **33** (generic `PLAN 909` count only; 0 explicitly named) | Includes `SLV-04/06/08`, `FLT-03/04/05`, `GLX-02/03`, `GRA-07/08`, `FRS-04/05/06`, `HFQ-01..05`, `MOM-02/03/05`, `ARM-04/05`, `CHG-03..06`, `INF-02..04`, `SKT-03/05/07` |
| **Low** | **20** | **0** | **2** (`904`: `CLS-04`; `907`: `GAR-08`) | **18** (generic `PLAN 909` count only) | — |
| **Total (`MODELS.md`)** | **92** | **0** | **39** | **53** (`2` High omitted + `51` generic `909`) | `0%` runtime closure between `bf97942` and `0ab74ae5b` |

---

<a id="falsified-model-claims"></a>
## Model claims falsified during Pass 2 (Neon Extra-High) and live execution

To maintain audit integrity and prevent wasted engineering effort, every model claim from Pass 1 (Carbon-High) or Pass 2 (Neon Extra-High) that failed source verification or live `0ab74ae5b` execution is documented below and excluded from `MOD-01`..`MOD-51`.

### Fully falsified claims (6 excluded findings)

| Claim ID | Orig Pass | Original Claim | Authoritative Refutation at `0ab74ae5b` |
|---|---|---|---|
| **`N1-02`** | Pass 2 Neon-XHigh | `vector_ar(select="aic")` returns `f64::NAN` from `inflation()` when `n_kish <= edf + 1`, silently bypassing `ModelBank`'s `max_error_inflation` noise gate | **FALSIFIED LIVE in Shard N3 Script 1:** `InflationForm::Bound::ratio(edf, n)` (`crates/rheon-core/src/inflation.rs:54-62`) returns `Some(f64::INFINITY)` — never `None` — for all `n > 0`. Furthermore, for `k >= 2`, `vector_ar/fit.rs:369` requires `df = n_kish - edf >= k >= 2` (so `n_kish <= edf + 1` is unreachable); at `k = 1, lags = 2`, exact boundary row 6 (`n_learned = 4, order = 2, edf = 3 => n == edf + 1`) is properly withheld (`pred = None, withheld_reason = "above_max_error_inflation"`, **`0` bypasses** across the entire stream). |
| **`C1-08`** | Pass 1 Carbon-High | `held_median.rs:401-402` swapped `w_lt` and `w_le`, making `Tree::centered_mad`'s treap fast path 100% dead code on every input; `Tree::rescale()` wrongly clears `exact = false` | **FALSIFIED in Pass 2 N2:** `held_median.rs` has no `weight_left_at` helper; `weight_left_past(m, d, inclusive)` (`L357-382`) is **not** swapped (`w_le` uses `inclusive = false`, `w_lt` uses `inclusive = true`). The $O(\log n)$ fast path succeeds on every `MAD > 0` stream and fails **only** at `MAD == 0` (`best == 0.0`), completely vindicating `PLAN 910` (`de7a0fc90`). Clearing `exact = false` in `Tree::rescale()` (`L237-247`) is also required for soundness because $2^{-512}$-scaled weights mixed with $2^0$ inserts are not exact. *(Minor confirmed secondary edge: when `!exact`, `Tree::quantile` `L310-335` tests single-node `n.w` at tie boundaries rather than tied-bucket sum.)* |
| **`C1-15`** | Pass 1 Carbon-High | `_spec_krls.py` (`max_dictionary=100` vs Rust `64`), `_spec.py::_from_json` unknown keys, and `_spec_knn`/`_spec_fm` cross-option validation are bugs | **FALSIFIED in Pass 2 N1:** (1) `_spec_krls.py` intentionally passes explicit Python default `max_dictionary=100` to Rust `budget`; (2) `_spec.py:200` `_from_json` delegates strict key rejection to Rust `Spec::list_from_json`; (3) `_spec_knn.py:198` and `_spec_fm.py` intentionally delegate cross-option checks to Rust `validate()` as the single authoritative validator. |
| **`C2-16`** | Pass 1 Carbon-High | `PLAN 904` & `PLAN 910` make flawed `holt` seasonal and `moments`/`dist_fit` 4th-moment claims | **FALSIFIED in Pass 2 N1:** `PLAN 904` (`docs/records/PLAN.md:951`) applies exclusively to `multinomial`/`ordinal`, and `PLAN 910` (`PLAN.md:957`) applies exclusively to `held_median.rs` (`MAD == 0`); neither plan makes the cited claims, and `holt.rs:98-169` already tracks seasonal bucket visits across `season_periods`. |
| **`C2-19`** | Pass 1 Carbon-High | `hawkes.rs` clamps per-entry `alpha_{ij} < 0.999 * beta_j`, allowing supercritical $\rho(\Gamma) = K \cdot 0.999 \gg 1$ | **FALSIFIED in Pass 2 N1:** `hawkes.rs` enforces stationarity via proper spectral-radius / projection controls, not a naive entrywise `0.999 * beta_j` clamp. *(The real `hawkes` defect uncovered in Pass 2 is raw `m * m` underflow on small marks — see [MOD-30](#mod-30).)* |
| **`C2-26`** | Pass 1 Carbon-High | `spectral.rs` suffers uncentered high-offset DC leakage and irregular-clock phase aliasing | **FALSIFIED in Pass 2 N1:** `spectral.rs:27-105` already implements both anchored floating-mean detrending (`detrend` with dynamic anchor re-centering and rounding-noise guard `R = 8 * eps * c * S`) and exact weighted Lomb–Scargle regression for irregular `d_clock`. |

### Key falsified sub-claims on retained findings

- **Systemic `WEIGHT_FLOOR = 1e-100` / `INPUT_BOUND = 1e100` guard (`crates/rheon-core/src/model.rs:864, 894`) missed by Pass 1 (`C1-05`, `C1-07`, `C2-13`) and Pass 2 N1 (`N1-04`):** `usable_weight(w)` drops any `0 < |w| < 1e-100` or `|w| > 1e100` at the Polars ingestion boundary. This falsifies (a) `C1-05`'s claimed single-row `w = 1e160` `ModelBank.load()` crash (`skipped = 200`), (b) direct un-aged `w = 1e-160`/`1e-165` reproductions in `C1-05`, `C2-13`, and `N1-04`'s headline `bocpd` (`skipped = 200`; `bocpd` also refuses `half_life`), and (c) naive `w = (1e-160, 1e160)` in `C1-07`. The surviving public-API defects are properly resized in [MOD-09](#mod-09) (`tobit` legal `w_own = 1e-100` + `label_clock` aging), [MOD-13](#mod-13) (`knn` legal `[1e-100, 1e100]` + decay), [MOD-30](#mod-30) (`hawkes` marks `m = 1e-165` bypassing `WEIGHT_FLOOR`), and [MOD-33](#mod-33).
- **`C1-02` `ModelBank.load()` crash (`label_clock` + `ClockHac`):** **Falsified live in Shard N3 Script 3** (`save_bytes -> load_bytes` succeeded cleanly, `rows_fed = 41`) because `label_delay.rs:1148-1180` releases monotone settlement stamps `(40.0, 45.0)`, never `(39.0, 38.0)`. The true High bank-level defect is settlement-time Bartlett overlap corruption ([MOD-46](#mod-46)), while direct `rheon-core` ring monotonicity stays in [CC-14](CROSS-CUTTING.md#cc-14).
- **`C1-07` `KnnWindow::scale` sub-claim:** Cleared in Pass 2 N1 (`knn/window.rs:484` guards zero/degenerate variance); `0.0 / 0.0 = NaN` and `d * d` overflow remain confirmed in [MOD-13](#mod-13).
- **`C2-09` `rcov/spot.rs` `clock_next` sub-claim:** Cleared in Pass 2 N1 (`rcov/spot.rs:141-225` implements `clock_next` for `ModelBank`); split-step lag-1 `lambda_2`, binary `w > 0`, and direct `step_row_into` remain in [MOD-31](#mod-31).
- **`C2-20` `bocpd` `ln(1 + z^2 / nu)` precision sub-claim:** Cleared in Pass 2 N1 (`bocpd.rs:4259, 4373` already uses `.ln_1p()`); remainder resized to Low in [MOD-44](#mod-44).
- **`C2-21` `corrchange` `change_action` / frozen-baseline sub-claim:** Cleared in Pass 2 N1 (`corrchange.rs` has no `change_action` parameter); unweighted `permutation_crit` resized to Low in [MOD-45](#mod-45).
- **`C2-22` `cluster/gmm.rs` `reg_covar` / `weight_concentration_prior` sub-claim:** Cleared in Pass 2 N1 (`gmm.rs:211, 240, 1207` defaults to scale-equivariant `GmmRegCovar::Scale` and has no `weight_concentration_prior`); `hmm.rs` `transition_prior` remains in [MOD-41](#mod-41).
- **`C2-27` `sgt` fixed first-batch bin edges & raw `w * w` sub-claims:** Cleared in Pass 2 N1 (`sgt.rs:374-630` implements dynamic adaptive quantization observers and omits `w * w` entirely); the real `sgt` bugs are [MOD-23](#mod-23) (High) and [MOD-25](#mod-25) (Low).
- **`C4-03` Pass 2 N1 unit-weight skepticism:** Pass 2 N1 speculated that `y === 0.3` with unit weights `w === 1.0` would not trigger a split in `HoeffdingTreeRegressor`; **Shard N3 Script 2 refuted N1's skepticism live**, confirming Pass 1 Shard 4 (`splits_in_tree = 1` on pure unit-weight `y === 0.3, w === 1.0`, [MOD-22](#mod-22)).
