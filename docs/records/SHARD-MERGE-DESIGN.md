<!-- kind: record -->

# Shard-Merge Design and Measurements (PLAN 528)

*Date: 2026-12-09 · Base: `v2.1.0` (`143eb1f23`), `SCHEMA_VERSION = 72` · Status: design measured + `rheon_core::shard_merge` implemented; Python/Polars API and §4 precision-mode choice open.*

This record answers the design and measurement questions in `docs/PLAN.md` task 528: which `rheon` model states are exact additive sums, how much state and time exact per-row superaccumulation costs versus merge-only exact accumulation, what ULP gap separates `1`, `7`, and `1,000` shards under both designs, and what a merged state can and cannot produce. Non-additive model families are surveyed in [MERGE-RESEARCH-529.md](MERGE-RESEARCH-529.md).

---

## 1. Exact Additive Models in `rheon`

A shard merge combines saved states produced from disjoint row partitions $S_1, \dots, S_M$ (where $\bigsqcup_s S_s = S$) into one state representing $S$. Merging is exact only when **no time ordering, exponential decay, sliding window, clock gap, or cross-row lag** enters the state:

- **Refused unconditionally:** finite `half_life` / `lam < 1` (`prior_scale != 1.0`), `window_size` / `window_rows`, clock-dependent gaps/sessions, lagged cross-moments (`marginal` lags/cross-lags, `ew_cov` lags, `calibration` HAC lags), dynamic priors (`ewridge` `long_half_life`/`session_shrink`), learned-edge histograms (`marginal` without fixed `bin_edges`, `dependence` without fixed edges), and sequential/drift detectors.

| Model | Additive sufficient statistics | Merge rule | Status in `rheon_core::shard_merge` |
|---|---|---|---|
| `ew_cov` (`EwCov`, `EwCovDiag`) | $(W, Q, n, \mu, C)$ | Multi-shard parallel Chan/Pébay via Shewchuk `Expansion` | Implemented (`merge_ewcovs`, `merge_ewcov_diags`); `ew_cov` Ledoit-Wolf deferred (§5 overlap) |
| `corr` | Same as `ew_cov` (`EwCov`) | Exact via `merge_ewcovs` | Implemented via `merge_ewcovs` |
| `gram` (`GramArrays` / `OwnedGram`) | $(W, \mu, C, w_t, \bar{y}_t, v_t, Q_t, \mu_t, c_t, E[zy])$ | Multi-shard exact `Expansion` parallel Chan (refuses `within`) | Implemented (`merge_grams`) |
| `ewridge` | Shared/per-target `Acc` (`EwCov` Grams + `Cross` + `TargetMoments`) | Merge `Acc` via exact `Expansion`, re-solve all grid slots once | Implemented (`merge_ewridges`; refuses decay, windows, `long_half_life`, `session_shrink`) |
| `lasso` | `Acc` (`EwCov` Grams + `Cross` + `TargetMoments`) | Merge `Acc` via exact `Expansion`, re-solve coordinate-descent path | Implemented (`merge_lassos`; refuses decay, windows, `select_half_life`) |
| `rls` | Information form $A = R^\top R$, $b_t = R^\top u_t$, $W, w_t, s_2$ | Subtract prior $\delta I$ (and $\delta \beta_0$) per shard, sum via `Expansion`, add prior once, Cholesky re-factor $R^\top R = A$ | Implemented (`merge_rls`; refuses decay) |
| `kalman` (no-drift) | Information form $J = P^{-1}$, $h = P^{-1}\beta$ when $Q = 0, \phi = 1, \lambda = 1$ | $\sum_s (J_s - J_0) + J_0$, $\sum_s (h_s - h_0) + h_0$ | Deferred (§5 overlap on `kalman.rs`) |
| `ew_class` | Per-class `EwCov` or `EwCovDiag` + class weights | Merge each class covariance via `merge_ewcovs`/`merge_ewcov_diags`, rebuild LDA/QDA factors | Implemented (`merge_ewclasses`; refuses decay, windows, shrinkage) |
| `marginal` | Pair moments $(W_t, Q_t, \mu_x, \mu_y, S_{xx}, S_{yy}, S_{xy})$ + fixed-edge `Mean` bins $(W, \mu, M_2)$ | Multi-shard exact `Expansion` Chan across pairs & fixed-edge cells | Implemented (`merge_marginals`; refuses decay, windows, lags, Huber/learned-edge bins) |
| `audit` | Per-column counts, Pébay 4th-order `Moments`, `CoMoments`, HLL++ registers, Misra-Gries, t-digest | Exact multi-shard Pébay/Chan + HLL max + single-pass sorted Misra-Gries/t-digest | Implemented (`merge_audits` / `Audit::merge_many_exact`; refuses `has_clock`, `gap_cap`, sliding HLL) |
| `calibration` | 2-column joint `EwCov` of $(\hat{y}, y)$ | Exact via `merge_ewcovs` | Implemented (`merge_calibrations`; refuses decay and HAC lags) |
| `ddsketch` (`DdSketchModel`) | Positive/negative bucket maps + zero weight + collapse floor | Exact `Expansion` bucket sum with max floor propagation + collapse to `max_state_bytes` | Implemented (`merge_ddsketches`, `merge_ddsketch_models`; refuses decay, windows) |
| `isotonic` | Sparse $(x, W, \sum w y)$ per distinct $x$ | Exact `Expansion` merge by ordered key + single PAV pass | Implemented (`merge_isotonic`; refuses decay, windows) |
| `ewm_moments`, `bandit` (LinUCB/Thompson), `spectral` (plain DFT), `seqtest` (fixed-$\lambda$) | Additive moments / $A = X^\top X$ / linear sums / log-e-values | Exact additive merge (see [MERGE-RESEARCH-529.md](MERGE-RESEARCH-529.md) proposal `529-A`) | Scoped for follow-on (`spectral` §5 overlap) |

---

## 2. Two Accumulation Architectures

Achieving invariance across arbitrary shardings has two distinct levels:

1. **Merge-only exact accumulation (Option A — `0` extra per-row bytes, `SCHEMA_VERSION = 72`):**
   - Each shard runs `rheon`'s existing `f64` centered Welford / Kahan / QR update with zero per-row changes.
   - At merge time, `rheon_core::shard_merge` combines all shards in one parallel pass using Shewchuk's exact `Expansion` arithmetic (`crate::exact::Expansion`) with a permutation-invariant mean anchor (`min` of shard means) and exact multi-shard parallel Chan deviations.
   - **Guarantee:** **0-ULP bit-identical permutation invariance** across every order of a fixed shard partition passed to one merge call (forward, reverse or shuffle), **0 extra state bytes**, **0% per-row slowdown**, and full `SCHEMA_VERSION = 72` compatibility. *(Corrected 2026-12-11: this said "arbitrary tree reduction" too, which no test held and which is false: a merge of merged states rounds twice, and a test now shows it moving. Trees of merges are associative only through the open state of §7.)*
   - **Limitation:** Different row-to-shard splits (`1` vs `7` vs `1,000` shards) accumulate `f64` rounding differently inside each shard before merging, producing a small rounding gap (measured in §3.4 below).

2. **Per-row exact superaccumulator (Option B — `SuperAcc` / Kulisch fixed-point, `SCHEMA_VERSION` `72 -> 73`):**
   - Each scalar sum ($W$, $Q$, $\sum w x_i$, $\sum w x_i x_j$) is stored in a `SuperAcc`: a 34-word `[u64; 34]` two's-complement fixed-point register (`272 B` = exact `34x` of an `8 B` `f64`) covering the entire IEEE-754 finite exponent range $2^{-1074} \dots 2^{1023}$ (`2,098` bits) plus `78` guard/sign bits (exact up to $2^{77}$ extreme-magnitude summands, rounded once to `f64` ties-to-even on read).
   - Products $w \cdot x_i$ and $w \cdot x_i x_j$ are split with error-free `TwoProd` (`fma`) before adding into `SuperAcc`, so shard addition is exact integer vector addition.
   - **Guarantee (as measured; see the correction at the end of this section):** **0-ULP bit-identical split AND permutation invariance** across `1`, `7`, `1,000`, or $N$ arbitrary shards, even on `offset = 1e8` and `cond(X'X) ~ 1e10` streams.
   - **Cost:** `~33-34x` larger state (breaching the `256 KiB` default per-group cap at $k = 43$ features), `13.9x..70.2x` slower per-row updates, and a `SCHEMA_VERSION` `72 -> 73` layout addition.


> **Correction at the merge (2026-12-09; a review of the code behind this record).** The "0 ULP" figures
> for Option B measure *agreement between splits*, not accuracy, and several merge paths are not exact:
>
> - `ExactGramAcc::to_ewcov` (`gramfit/shard_merge.rs`) held the raw sums exactly but centered in `f64`,
>   `raw_sum/W - m_i m_j`. On the `offset_1e8` stream below (`x ~ ±1e8`, unit spread) that subtraction
>   cancels two numbers near `1e16`, whose spacing is 2, so the covariance it read was wrong by
>   **order 1** on a variance of about 1, identically on every split. *Fixed on branch `tree-fixes`
>   (2026-12-09):* it now forms `W·Sxx − Sx·Sxᵀ` from the sums' exact parts in expansion arithmetic,
>   rounds it once and divides by `W²`; at offset `1e8` it matches the oracle's exactly rounded
>   co-moment within 8 rounding errors (`exact_gram_centres_exactly_at_an_offset_of_1e8`). The
>   `SuperAcc` column below predates the fix. *Since PLAN 1050* both are whole numbers of any size and
>   their quotient is rounded once: as doubles `W·Sxx` overflowed at a weight of `1e55` on a value of
>   `1e100`.
> - `merge_audit_moments` rounds each shard's rescaled moments, its deviation `d`, and the `d²`, `d³`,
>   `d⁴` and cross terms to `f64` before the exact sum: it is permutation-invariant, but not exact (its
>   doc now says so).
> - `precision_scale` cannot be exact: one model over the rows holds `w_first / W`, which depends on the
>   rows' order, and shards have none. The merge takes the least shard first-row weight (`s_s·W_s`, a
>   product of rounded ratios) over the merged `W`, a convention, documented as such at the merge.
> - `merge_ewridges` dropped `wsig`/`sig2`, so `sigma2()` read 0 after a merge. *Fixed:* each target's
>   residual variance is the shards' pooled by their weights, `Σ w_s v_s / Σ w_s`
>   (`merged_ridge_keeps_the_pooled_residual_variance`).
>
> So the A/B decision in §6 is between permutation invariance at no cost (A) and split invariance at the
> cost stated (B). With the fix to `to_ewcov`, B's covariance is exact to the rounding of its last
> division; A's matches the exact covariance of the rows to the split errors measured in §3.4.

---

## 3. Empirical Measurements (`AMD EPYC 9B14`)

All timings were collected on `AMD EPYC 9B14` (`x86_64`, `Linux`, `--release`), pinned to one logical CPU (`taskset -c 0`), host load `1.14 -> 1.11`, reporting the median of 5 runs after warm-up (`N = 20,000` rows per run for update timings and ULP sweeps).

### 3.1 Per-Group State Memory Footprint (`ExactGramAcc` vs `EwCov`)

For $k$ features, `ExactGramAcc` holds $2 + k + k(k+1)/2$ `SuperAcc` registers (`272 B` each) plus `16 B` metadata; `EwCov` holds $3 + 2k + k(k+1)/2$ `f64` words (`8 B` each, lower-triangle packed). For comparison, `ExpGram` stores a Shewchuk `Expansion` (`Vec<f64>` per entry; `live_bytes` below is the heap payload on `N(0,1)` data, which can grow up to `40 * 8 = 320 B`/entry on mixed-exponent streams).

| $k$ | `EwCov` core (B) | `EwCov` msgpack (B) | `ExactGramAcc` (`SuperAcc`) (B) | Growth vs `EwCov` | `256 KiB` cap (`262,144 B`) | `ExpGram` live heap on `N(0,1)` (B) |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 224 | 469 | 5,984 | 26.7x | OK | 464 |
| 20 | 2,024 | 4,118 | 63,104 | 31.2x | OK | 5,376 |
| 41 | 7,568 | 16,025 | 245,888 | 32.5x | OK | — |
| 42 | 7,920 | 16,790 | 257,584 | 32.5x | OK (max under cap) | — |
| **43** | **8,280** | — | **269,552** | **32.6x** | **EXCEEDS `256 KiB`** | — |
| 50 | 11,024 | 23,558 | 360,944 | 32.7x | EXCEEDS (`1.38x` cap) | 31,416 |
| 100 | 42,024 | 91,958 | 1,401,344 | 33.4x | EXCEEDS (`5.35x` cap) | 122,824 |
| 200 | 164,024 | 363,759 | 5,522,144 | 33.7x | EXCEEDS (`21.1x` cap) | — |
| 250 | 255,024 | 567,159 | 8,602,544 | 33.7x | EXCEEDS (`32.8x` cap) | — |

Plain `EwCov` stays inside the `256 KiB` default cap up to $k = 250$ features; `ExactGramAcc` crosses `256 KiB` at **$k = 43$**.

### 3.2 Per-Row Update Latency (`ns/row`, `N = 20,000`, `taskset -c 0`)

| $k$ | `EwCov` default (ns/row) | `EwCov` no-runs (ns/row) | Merge-only overhead | `ExactGramAcc` (`SuperAcc`, ns/row) | `SuperAcc` vs `EwCov` | `ExpGram` (ns/row) | `ExpGram` vs `EwCov` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 24.7 | 21.3 | **0%** (`1.00x`) | 294.7 | **13.9x slower** | 2,000.2 | 94.1x slower |
| 20 | 104.9 | 91.7 | **0%** (`1.00x`) | 3,783.5 | **41.3x slower** | 25,343.9 | 276.5x slower |
| 50 | 399.7 | 373.3 | **0%** (`1.00x`) | 21,996.4 | **58.9x slower** | 152,467.2 | 408.4x slower |
| 100 | 1,288.2 | 1,246.1 | **0%** (`1.00x`) | 87,470.0 | **70.2x slower** | 591,917.1 | 475.0x slower |

`SuperAcc` is `6.7x..6.9x` faster than per-row Shewchuk `Expansion`, yet still `13.9x..70.2x` slower than `EwCov::update`, making it unsuitable as an always-on default.

### 3.3 One-Time Merge Latency (`us`, `k = 20` and `k = 50`)

| $k$ | Shards | `merge_ewcovs` (`Expansion`, us) | `merge_ewridges` (`Expansion`, us) | `ExactGramAcc::merge_all` (`SuperAcc`, us) |
|---:|---:|---:|---:|---:|
| 20 | 7 | 1,995 | 2,173 | 58 |
| 20 | 1,000 | 160,285 | 178,253 | 9,317 |
| 50 | 7 | 11,605 | 12,128 | 350 |
| 50 | 1,000 | 986,027 | 1,005,359 | 56,534 |

*Note:* `merge_ewcovs` / `merge_ewridges` currently use `Expansion` inside the merge loop; replacing the merge-time temporary accumulator with transient stack `SuperAcc` registers would cut merge latency by `~17-34x` (`1,000` shards at $k = 50$ from `~1.0 s` to `~50 ms`) with **zero** change to per-row state or `SCHEMA_VERSION`.

### 3.4 Exact ULP and Relative Divergence (`1` vs `7` vs `1,000` Shards, `N = 20,000`, `k = 5`)

Three streams were partitioned modulo shard count (`(i * 37 + 11) % M`) and merged in forward, reversed, and shuffled shard orders:

- `standard_N01`: i.i.d. unit-variance features, $y = 2 + 1.5 x_0 - 0.7 x_1 + 0.4 x_2 + 0.05 \varepsilon$.
- `offset_1e8`: $x_0 = 10^8 + z_0$, $x_1 = -10^8 + z_1$, $x_{2..4} = z_{2..4}$ (catastrophic cancellation test).
- `illcond_1e10`: $x_1 = x_0 + 10^{-5} z_1$, $x_3 = x_2 + 10^{-5} z_3$ ($\kappa(X^\top X) \approx 10^{10}$), solved with `ridge = 1e-3` and near-unregularized `ridge = 1e-12`.

| Stream | Shards | Merge-only perm ULP (`cov` / `ridge`) | `SuperAcc` split ULP (`1` vs `M`) | Merge-only mean max ULP | Merge-only cov max ULP (rel) | Merge-only `ridge=1e-3` max ULP (rel) | Merge-only `ridge=1e-12` max ULP (rel) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_N01` | 7 | **0 / 0** | **0** | 3 | 219 (`2.77e-14`) | 7,222 (`1.23e-12`) | 7,303 (`1.15e-12`) |
| `standard_N01` | 1,000 | **0 / 0** | **0** | 7 | 235 (`4.64e-14`) | 5,781 (`9.87e-13`) | 5,861 (`9.26e-13`) |
| `offset_1e8` | 7 | **0 / 0** | **0** | 88 | 3,812 (`5.36e-13`) | 2,114 (`2.81e-13`) | 2,195 (`3.10e-13`) |
| `offset_1e8` | 1,000 | **0 / 0** | **0** | 88 | 912 (`1.28e-13`) | 2,416 (`3.21e-13`) | 2,524 (`3.57e-13`) |
| `illcond_1e10` | 7 | **0 / 0** | **0** | 3 | 202 (`4.24e-14`) | 90,190 (`1.25e-11`) | 1.76e12 (`2.34e-4`) |
| `illcond_1e10` | 1,000 | **0 / 0** | **0** | 2 | 195 (`4.09e-14`) | 87,053 (`1.21e-11`) | 1.81e12 (`2.40e-4`) |

*The `SuperAcc` split column is agreement between splits, not accuracy: measured before `to_ewcov` centered exactly, every split read the same covariance on `offset_1e8`, wrong by order 1 (see the correction in §2, which records the fix).*

**Key conclusions:**
1. **Permutation invariance is exact (`0` ULP)** under merge-only accumulation across all three streams and both `7` and `1,000` shards.
2. **Well-conditioned & offset-`1e8` split error** under merge-only is $3 \times 10^{-14}$ to $5 \times 10^{-13}$ relative (within $\sim 10^{-12}$ on ridge coefficients) because `EwCov` uses centered Welford + Kahan `m_lo` and `shard_merge` uses a permutation-invariant mean anchor.
3. **Ill-conditioned split amplification:** At $\kappa(X^\top X) \approx 10^{10}$ with negligible regularization (`ridge = 1e-12`), the $\sim 4 \times 10^{-14}$ shard-level Gram rounding is amplified by $\kappa$ to `2.4e-4` relative error on the unregularized coefficients. Only per-row exact accumulation (`SuperAcc`, `0` ULP) eliminates split dependence on ill-conditioned unregularized solves.

---

## 4. What a Merged State Can and Cannot Produce

- **Can produce:**
  - The pooled final model state (coefficients, precision/covariance matrices, class parameters, quantile sketches, calibration slope/intercept, isotonic step function, marginal linear & fixed-edge bin statistics, audit moments/HLL/heavy hitters).
  - Post-merge serving (`predict`) and continued streaming (`fit_predict(..., load_state=merged)`).
  - Cross-group or cross-shard batch solves (`rheon.gram.*` from merged Grams).
- **Cannot produce:**
  - Per-row prequential (out-of-sample) predictions over the combined dataset: each shard only observed its own subset when producing row-by-row predictions, and prequential forecasts depend strictly on row order.
  - Lagged co-moments across shard boundaries (`marginal` lags/cross-lags, `ew_cov` lags, `calibration` HAC lags), because adjacent rows in time may live in different shards.
  - Decayed (`half_life < inf`), windowed (`window_size` / `window_rows`), clocked, or session-shrunk states.
  - Learned-edge bin histograms (`marginal` without explicit `bin_edges`) whose bin cuts depend on each shard's warm-up rows.

---

## 5. Schema-72 Core Implementation Delivered

`crates/rheon-core/src/gramfit/shard_merge.rs` (re-exported as `pub use gramfit::shard_merge;` in `rheon-core`) implements the non-§5 core merge primitives without modifying `SCHEMA_VERSION` (`72`) or any §5-owned files (`ewcov.rs`, `ewcov/diag.rs`, `kalman.rs`, `stream.rs`, `bank.rs`):

- Exact fixed-point superaccumulator: `SuperAcc` (`272 B`, exact ties-to-even `to_f64`) and `ExactGramAcc` (`update`, `merge_all`, `to_ewcov`, `state_bytes`).
- Exact permutation-invariant merge functions refusing decay, windows, clocks, lags, dynamic priors, and mismatched configs:
  `merge_ewcovs`, `merge_ewcov_diags`, `merge_grams`, `merge_ewridges`, `merge_lassos`, `merge_rls`, `merge_ewclasses`, `merge_ddsketches`, `merge_ddsketch_models`, `merge_marginals`, `merge_audits`, `merge_calibrations`, `merge_isotonic`.
- Unit tests (`crates/rheon-core/src/gramfit/shard_merge.rs`, 5 tests): exact `SuperAcc` vs `Expansion` edge cases (ties-to-even, subnormals, $10^{100}$ cancellation), `0`-ULP `1`/`7`/`1,000`-shard split & permutation bit-identity on `ExactGramAcc`, `0`-ULP permutation bit-identity across `7` and `1,000` shards on `EwCov` (with `1e8` offset), `EwRidge` (single-target + multi-target `OwnRows` & `Pairwise`), `GramArrays`, `Rls`, `Lasso`, `EwClass` (`Full` & `Diagonal`), `DdSketchModel`, `Marginal` (with fixed-edge bins), `Audit`, `Calibration`, `Isotonic`, and explicit refusal of decayed/windowed/lagged states.

---

## 6. Open Decisions for User / Coordinator (§4)

Before wiring a user-facing `merge_states(paths)` / `ModelBank.merge(...)` Polars/Python API and freezing `v73` fixtures on `macos-aarch64`:

1. **Precision contract (Option A vs Option B):**
   - **Option A (recommended default):** Ship merge-only exact accumulation (`0` extra bytes, `0%` per-row cost, `0`-ULP permutation invariance across merge orders, `~1e-13` relative split error on well-conditioned data, `SCHEMA_VERSION = 72` unchanged). Optionally swap internal merge-time `Expansion` for transient `SuperAcc` to make 1,000-shard merges `~20x` faster.
   - **Option B (opt-in `exact_shards=True`):** Add an opt-in per-row `SuperAcc` mode (`34x` state size -> breaches `256 KiB` cap at $k = 43$, `14x..70x` slower per row, `SCHEMA_VERSION` `72 -> 73` optional layout) for workloads requiring `0`-ULP `1`-vs-`7`-vs-`1,000` split bit-identity on ill-conditioned unregularized solves. *(Corrected 2026-12-09: split bit-identity, not accuracy; `to_ewcov` would need exact centering first, see §2.)*
2. **Public API shape (`rheon.polars` / `rheon` CLI):** `rp.merge_states(paths, out=...)` / `bank.merge_states(...)` operating on saved state bytes/files, refusing any bank containing non-additive specs or decayed/windowed/clocked configs, plus §5 models (`kalman` no-drift, `ew_cov` Ledoit-Wolf, `spectral` plain DFT) and `529-A` exact models (`ewm_moments`, `bandit`, `seqtest` fixed-$\lambda$).

---

## 7. Option A as shipped (2026-12-11, PLAN 528)

The coordinator adopted Fable's answer (`.claude/coord/fable-2026-12-10/ANSWERS.md`, Q1): bit-identical split invariance cannot be had from the merge side, since a permutation-invariant merge of single-row shards returns one answer for two row orders whose one-shard states differ. So Option A ships under a contract of exact laws plus an accuracy bound. Option B is not built, and Option C (ReproBLAS binned sums, about 6x the state, opt-in) is the user's cost call, undecided.

**The contract, each clause a test** (`crates/rheon-core/src/gramfit/shard_merge/contract_tests.rs`):

1. *Exact, to the byte.*
   - Any order of the input list gives the same msgpack bytes: every family (`ew_cov`, `ew_cov_diag`, `ewridge` own-rows and pairwise, `lasso`, `rls`, `ew_class` full and diagonal, `marginal`, `audit`, `calibration`, `isotonic`, `ddsketch`, `merge_grams`), four streams, 7 and 1,000 shards plus an empty one, forward, reverse and four shuffles (`every_order_of_the_shards_merges_to_the_same_bytes`). It held on the flat merge as found; the laws were written first and run on the old build.
   - A pool of 1 thread and of 4 give the same bytes for the re-solved `ewridge` and `lasso` merges (`any_pool_size_merges_to_the_same_bytes`).
   - Across OSes: fabricated shards (integer draws only) merge to a pinned FNV-1a hash of the bytes (`the_merged_sums_are_the_same_bytes_on_every_platform`). Shards built by the per-row path are as portable as that path; the merge itself calls no math library.
   - `merge([s])` is `s` for the sums: weight, squared-weight sum, rows, each mean as its two parts read as one value, each co-moment, to the bit, on four streams (`one_state_merges_to_its_own_sums`). Not the other fields: runs restart, and the prior scale is re-derived.
   - A merged state loads, re-saves to the same bytes, and continues; two orders' merges fed 200 more rows stay the same bytes at every row (`a_merged_state_loads_resaves_and_continues`).
2. *Bounded.* `|ĉ_ij − c_ij| ≤ γ_{2n+2} √(c_ii c_jj)`, `|m̂_i − m_i| ≤ γ_{2n+2} √c_ii` (two parts) and `|Ŵ − W| ≤ γ_n W`, `n` the rows of positive weight, against the rows' exact moments in 2,048-bit `dashu` floats (`oracle::exact::weighted_moments`). The single-run bound is the condition module's item 1 (`|C − C*| ≤ γ_{2n+1} M`, `M`'s entries at most `√(c_ii c_jj)`); the merge adds the shards' bounds weighted by `w_s/W` (at most the pooled one by Cauchy-Schwarz, since within-shard spread is at most the total) and one rounding. Held on `Realistic`, `Offset` (1e8), `IllConditioned` (1e10) and `Degenerate` (a constant column, weights 1e-3..1e3, a fifth of rows at weight 0), for one run and 1, 7 and 1,000 shards. Share of the bound used at worst: one run 0.4% / 0.6% / 0.6% / 1.8%; 7 shards at most 0.1%; 1,000 shards at most 0.03%. A fit: slopes solved (faer LU) from the merged moments lie within `2 × forward_bound(κ, η)` (Higham Th. 7.2) of those from the exact moments, `η` the moments' bound over their norms plus the solves' backward errors (`a_merged_fit_is_within_the_bound_times_the_condition`). Measured: `κ = 4.2e10`, slopes off by 1.3e-5 (7 shards) and 4.6e-6 (1,000) against a bound of 0.21; at `κ` of 3 to 5, under 1e-15.
3. *Not promised, and shown to move* (`a_merge_of_finalized_merges_and_another_split_are_not_promised_the_same_bits`): a merge of finalized merges, and another split of the same rows.

**The control** (`a_shuffled_single_run_spreads_as_far_as_a_split`): one run over the same rows in 20 orders spreads its co-moments by 1.5e-14 / 1.1e-14 / 1.3e-14 of `√(c_ii c_jj)` (realistic, offset, ill-conditioned); 1, 7 and 1,000 shards spread by 3.1e-15 / 4.6e-15 / 3.1e-15. A split moves the bits less than a shuffle does, so split invariance would promise more than the unsharded model delivers.

**Inputs.** A merge's inputs are reproducible only if each shard's own row order is: a shard's state is its rows in its order.

**Atoms** (in `docs/GRAM.md`, *Pooling blocks*, for `rheon.gram.merge`, which folds in list order): fix the finest partition (a file, a day), keep one state or Gram per atom, pool all atoms in one call in a fixed order. Any worker count then gives the same bytes (`tests/test_gram_page.py`). The Rust merge needs no fixed order (its sums are exact), only the one flat call or the open form.

**The open merged state** (`shard_merge/open.rs`, `OpenEwCov`): `W`, `Q`, `S_i = Σ w m_i`, `P_ij = Σ w m_i m_j`, `T_ij = Σ w c_ij` in `SuperAcc`s (each shard mean as its two parts, products split exactly), mergeable again with `merge_all`, finalized by `to_ewcov` / `to_ewcov_diag`: `m_i = S_i/W`, `c_ij = (W T + W P − S_i S_j)/W²`, numerators and denominators exact as whole numbers of any size (`whole.rs`: as doubles `W² x²` leaves the range at legal weights and values), each quotient rounded once to nearest even by `div_rn` (bracketing the quotient of their leading digits by the sign of the exact remainder; held against 2,048-bit floats and on exact ties). `merge_ewcovs` and `merge_ewcov_diags` now go through it, so the flat merge and any tree of open merges are the same bytes (`any_tree_of_open_merges_finalizes_to_the_flat_merge`, every tree node saved and read back). Saved form: each `SuperAcc` as its sign, its first nonzero word and the words up to the sign's fill; a schema field refuses another build's file, and damaged words are refused. Cost: nothing per row; `272·(2 + k + k(k+1))` B in memory (k = 3: 4,624 B; k = 20: 120,224 B); saved, 810 B at k = 3 and 19,806 B at k = 20, against the `ew_cov` state's 289 B and 4,120 B (about 3x and 5x). Not a `ModelState`: no schema bump and no fixture. `merge_ewcovs` was also hardened: shards that differ in block size or in keeping runs are refused, where the first shard's setting was taken.

**Left open:**
- The open form covers the `EwCov` / `EwCovDiag` sums: `ew_cov`, `corr`, `calibration`, `ew_class`'s classes and the Grams inside `ewridge` and `lasso` all merge through `merge_ewcovs`. `ewridge`/`lasso`'s cross-moments and target moments, `rls`, `marginal`, `audit`, `ddsketch`, `isotonic` and `merge_grams` keep their flat, permutation-invariant merges: all states in one call.
- No bank, Python or CLI surface calls the shard merge yet (§6 item 2).
- Option C: the user's call.
- Fable's yardstick on `illcond_1e10` (the 2.4e-4 of a coefficient against its standard error) is not measured.
