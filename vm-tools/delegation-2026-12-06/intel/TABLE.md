# PLAN 586 Intel Table (`intel/TABLE.md`): x86-64 vs arm64 across all 247 frozen cases

Prepared 2026-12-07 for Part F synthesis. Joins native x86-64 Callgrind counts (`I1`), native x86-64 both-layout ABBA timing (`I2`), and arm64 results (`586-results/P1..P12a.md.txt`; `P13` not attached).

## Hardware, toolchain, and classification rules

- **x86-64 host (I1 + I2):** `AMD EPYC 9B14` (4 vCPUs / 2 physical cores x 2 SMT threads, 64 KiB L1d/L1i, 2 MiB L2, 32 MiB L3, KVM, AVX2/FMA/AVX-512), `Linux-7.0.0-1018-gcp-x86_64-with-glibc2.39`, `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `lld 18.1.3`, `valgrind 3.22.0` (`I1/D1 32 KiB 8-way`, `LL 512 MiB 2-way` simulated).
- **x86-64 load & cap:** all runs single-threaded under `taskset -c 0,1 nice -n 10` (`<= 1` vCPU = 25% capacity). I2 ABBA logged loads `1.07-2.25` (`default r1/r2`), `1.22-4.54` (`aligned r1..r4`), `1.39-4.31` (focused `12x15` tie-breaker); full per-replica table in `I2.md`. I1 Callgrind (`v210`) ran at load `3.12 -> 2.68` (deterministic simulation).
- **arm64 reference:** M4 Pro (14 cores, 48 GB), `586-results/P1.md.txt` through `P12a.md.txt` (`v200 = 5122b435e`, `pre584 = 3d174eac1`, `v210 = 143eb1f23`).
- **Hardware `perf stat`:** unavailable (`kernel.perf_event_paranoid = 4`, left unmodified per policy); x86 instruction/cache/branch counts come from I1 Callgrind.
- **Definition of `platform worse` (CLAUDE.md, "no platform worse"):**
  1. **Verdict worse:** x86 I2 counts **SLOWER in both layouts** (beyond the identical-binary control and `> 3%`) while arm64 was level, one-layout-only, or FASTER.
  2. **Magnitude worse:** both platforms count SLOWER in both layouts, and x86's slowdown exceeds arm64's by `>= 8 pp` mean (or `>= 5 pp` even comparing x86's lower layout to arm64's higher layout).
  3. **Win lost:** arm64 counted **FASTER in both layouts**, while x86 fell to **level** with tight controls.
- **`agree (wide ctl)` vs `platform better`:** cases where arm64 counted SLOWER/FASTER and x86's point ratios agree closely, failing one layout on x86 only because host background load widened the aligned control (`spread > 12%`), are explicitly marked `agree (wide ctl)` rather than `platform better`.

**Summary counts (190 cases with both arm64 P1..P12a and x86 I2 timing, excluding 4 `v210`-only and 11 `P13`):** **`34` `platform worse`** (23 verdict, 9 magnitude, 2 win lost), **`19` `platform better`**, **`6` `agree (wide ctl)`**, remainder agree in verdict and magnitude.

## 1. Ranked `platform worse` cases (x86 disagrees adversely with arm64)

| rank | part | case | base | arm64 ratio d / a (verdict) | arm64 instr | x86 ratio d / a (verdict) | x86 Ir delta | x86 D1mr / Bcm (base -> v210) | why `platform worse` |
|---:|---|---|---|---|---:|---|---:|---|---|
| 1 | P4 | `bandit_eps_greedy_k21` | pre584 | 3.829 / 3.846 (SLOWER) | +653.2% | **4.183 / 4.128** (SLOWER) | +637.9% | 3.5->3.6 / 80.2->1,467.5 | x86 4.18/4.13 vs arm64 3.83/3.85 (+32 pp) |
| 2 | P5 | `holt_seasonal_add` | pre584 | 1.021 / 1.014 (level) | +21.6% | **1.229 / 1.220** (SLOWER) | +21.5% | 0.5->0.5 / 1.1->1.1 | x86 SLOWER both (1.23/1.22) vs arm64 level (1.02/1.01) |
| 3 | P2 | `bocpd_clock_hazard` | pre584 | 1.881 / 1.879 (SLOWER) | +105.8% | **2.096 / 2.075** (SLOWER) | +117.9% | 1.5->5.7 / 61.3->87.4 | x86 2.10/2.08 vs arm64 1.88/1.88 (+21 pp) |
| 4 | P5 | `holt_seasonal_mul_damped` | pre584 | 1.453 / 1.383 (SLOWER) | +51.1% | **1.568 / 1.573** (SLOWER) | +33.4% | 0.5->0.5 / 1.1->2.1 | x86 1.57/1.57 vs arm64 1.45/1.38 (+15 pp) |
| 5 | P5 | `holt` | v200 | 1.370 / 1.370 (SLOWER) | +38.9% | **1.511 / 1.515** (SLOWER) | +25.2% | 0.4->0.4 / 0.0->0.0 | x86 1.51/1.51 vs arm64 1.37/1.37 (+14 pp) |
| 6 | P6 | `bank_seqtest_groups` | v200 | 1.124 / 1.134 (SLOWER) | +13.9% | **1.290 / 1.246** (SLOWER) | +14.9% | 177.2->225.1 / 16.6->22.3 | x86 1.29/1.25 vs arm64 1.12/1.13 (+14 pp) |
| 7 | P6 | `pa` | v200 | 0.865 / 0.859 (FASTER) | -11.7% | **0.987 / 0.969** (level) | -6.0% | 2.9->2.9 / 2.0->5.0 | win lost on x86 (0.99/0.97 vs arm64 0.86/0.86) |
| 8 | P2 | `bocpd` | v200 | 1.988 / 1.963 (SLOWER) | +102.4% | **2.108 / 2.071** (SLOWER) | +120.5% | 1.4->13.3 / 65.4->80.5 | x86 2.11/2.07 vs arm64 1.99/1.96 (+11 pp) |
| 9 | P11a | `formula_target_held1k` | v200 | 0.973 / 0.961 (level/a FASTER) | +1.2% | **1.074 / 1.073** (SLOWER) | +1.1% | 58.6->72.2 / 50.4->44.5 | x86 SLOWER both (1.07/1.07) vs arm64 level/a FASTER (0.97/0.96) |
| 10 | P2 | `bocpd_nb_hazard` | pre584 | 1.850 / 1.911 (SLOWER) | +102.3% | **1.984 / 1.983** (SLOWER) | +108.5% | 1.5->3.9 / 58.4->80.7 | x86 1.98/1.98 vs arm64 1.85/1.91 (+10 pp) |
| 11 | P7 | `hmm` | v200 | 1.300 / 1.318 (SLOWER) | +36.0% | **1.374 / 1.422** (SLOWER) | +36.3% | 0.9->0.9 / 32.7->63.3 | x86 1.37/1.42 vs arm64 1.30/1.32 (+9 pp) |
| 12 | P1 | `glm_poisson_k4` | pre584 | 2.232 / 2.237 (SLOWER) | +86.9% | **2.360 / 2.280** (SLOWER) | +83.8% | 1.1->1.1 / 37.0->69.4 | x86 2.36/2.28 vs arm64 2.23/2.24 (+9 pp) |
| 13 | P12a | `lasso_window` | pre584 | - (level) | <=+1% | **1.093 / 1.063** (SLOWER) | +6.3% | 62.9->63.5 / 173.2->195.8 | x86 SLOWER both (1.09/1.06); arm64 level |
| 14 | P7 | `hmm_smooth_lag` | pre584 | 1.004 / 1.006 (level) | +4.0% | **1.064 / 1.044** (SLOWER) | +2.9% | 2.0->1.3 / 81.7->81.4 | x86 SLOWER both (1.06/1.04) vs arm64 level (1.00/1.01) |
| 15 | P9 | `garch_h5` | pre584 | 1.023 / 1.037 (level) | +4.2% | **1.078 / 1.071** (SLOWER) | +5.0% | 0.6->0.6 / 31.8->26.1 | x86 SLOWER both (1.08/1.07) vs arm64 level (1.02/1.04) |
| 16 | P11a | `scale_bank_by_embargo_small` | v200 | 1.085 / 1.091 (no (d only)) | +5.3% | **1.169 / 1.083** (SLOWER) | +4.6% | 44,539->51,953 / 33,034->29,252 | x86 SLOWER both (1.17/1.08); arm64 no (d only) |
| 17 | P12a | `lasso_positive` | pre584 | 1.045 / 1.045 (level) | +5.8% | **1.073 / 1.093** (SLOWER) | +7.1% | 3.6->3.3 / 94.7->104.9 | x86 SLOWER both (1.07/1.09); arm64 level |
| 18 | P5 | `spectral_lombscargle` | pre584 | 1.058 / 0.960 (level) | +4.2% | **1.050 / 1.038** (SLOWER) | +5.5% | 0.6->0.6 / 12.0->9.8 | x86 SLOWER both (1.05/1.04); arm64 level |
| 19 | P8 | `pca_ccipca` | pre584 | 1.056 / 1.066 (no (a only)) | +12.0% | **1.099 / 1.094** (SLOWER) | +12.5% | 3.0->3.1 / 14.0->15.0 | x86 SLOWER both (1.10/1.09); arm64 no (a only) |
| 20 | P8 | `ew_cov_oas` | pre584 | 1.000 / 1.037 (no (a only)) | +2.8% | **1.049 / 1.051** (SLOWER) | +2.8% | 1.2->1.2 / 9.0->15.0 | x86 SLOWER both (1.05/1.05); arm64 no (a only) |
| 21 | P1 | `glm_gamma_inverse_k20` | pre584 | 1.004 / 1.003 (level) | +2.5% | **1.035 / 1.035** (SLOWER) | +4.1% | 3.1->3.1 / 400.6->386.4 | x86 SLOWER both (1.04/1.03); arm64 level |
| 22 | P8 | `dep_mi` | pre584 | 1.015 / 1.009 (level) | +5.3% | **1.039 / 1.038** (SLOWER) | +3.0% | 122.2->162.9 / 2,663.8->2,672.8 | x86 SLOWER both (1.04/1.04); arm64 level |
| 23 | P9 | `power_variation` | pre584 | 1.034 / 1.030 (level) | +3.2% | **1.066 / 1.049** (SLOWER) | +3.9% | 0.7->0.7 / 49.1->42.2 | x86 SLOWER both (1.07/1.05); arm64 level |
| 24 | P6 | `seqtest` | v200 | 1.100 / 1.082 (no (1 layout/set)) | +9.0% | **1.110 / 1.114** (SLOWER) | +6.8% | 0.4->0.4 / 1.0->3.0 | x86 SLOWER both (1.11/1.11); arm64 no (1 layout/set) |
| 25 | P6 | `quantile` | v200 | 0.959 / 0.966 (FASTER) | -5.9% | **0.982 / 0.977** (level) | -4.0% | 10.9->12.8 / 73.3->72.0 | win smaller/level on x86 (0.98/0.98 vs arm64 0.96/0.97) |
| 26 | P8 | `ew_cov_fixed_shrink` | pre584 | 1.036 / 1.023 (no (d only)) | +2.5% | **1.033 / 1.033** (SLOWER) | +2.5% | 1.2->1.2 / 8.0->11.9 | x86 SLOWER both (1.03/1.03); arm64 no (d only) |
| 27 | P8 | `dep_xi` | pre584 | 1.034 / 1.040 (no (a only)) | +4.7% | **1.042 / 1.037** (SLOWER) | +3.6% | 86.0->67.6 / 478.0->503.1 | x86 SLOWER both (1.04/1.04); arm64 no (a only) |
| 28 | P6 | `sgd_huber_refit` | v200 | 1.042 / 1.025 (level) | +5.2% | **1.033 / 1.037** (SLOWER) | +3.7% | 362.6->390.7 / 95.2->89.0 | x86 SLOWER both (1.03/1.04); arm64 level |
| 29 | P5 | `holt_h5` | pre584 | 1.096 / 1.097 (level (wide ctl)) | +10.6% | **1.094 / 1.094** (SLOWER) | +8.6% | 0.5->0.5 / 1.0->2.0 | x86 SLOWER both (1.09/1.09); arm64 level (wide ctl) |
| 30 | P5 | `vector_ar` | pre584 | 1.080 / 1.075 (borderline (6r yes/12r no)) | +4.8% | **1.077 / 1.070** (SLOWER) | +5.3% | 56.1->85.6 / 351.3->392.9 | x86 SLOWER both (1.08/1.07); arm64 borderline (6r yes/12r no) |
| 31 | P5 | `spectral` | pre584 | 1.088 / 1.067 (no (a only)) | +6.1% | **1.076 / 1.070** (SLOWER) | +7.9% | 0.4->0.4 / 8.8->8.8 | x86 SLOWER both (1.08/1.07); arm64 no (a only) |
| 32 | P9 | `hawkes` | pre584 | 1.044 / 1.057 (no (a 6r only)) | +5.7% | **1.037 / 1.044** (SLOWER) | +4.5% | 0.4->0.4 / 23.1->26.1 | x86 SLOWER both (1.04/1.04); arm64 no (a 6r only) |
| 33 | P6 | `marginal` | v200 | 1.048 / 1.061 (level) | +4.5% | **1.041 / 1.048** (SLOWER) | +3.7% | 2.9->2.9 / 1.0->1.0 | x86 SLOWER both (1.04/1.05); arm64 level |
| 34 | P3 | `kalman` | v200 | 1.051 / 1.107 (no (d only)) | +6.9% | **1.038 / 1.052** (SLOWER) | +1.6% | 3.0->3.0 / 87.0->83.3 | x86 SLOWER both (1.04/1.05); arm64 no (d only) |

## 2. `platform better` cases (x86 genuinely faster or materially less regressed than arm64, tight controls)

| part | case | base | arm64 ratio d / a (verdict) | arm64 instr | x86 ratio d / a (verdict) | x86 Ir delta | note |
|---|---|---|---|---:|---|---:|---|
| P3 | `kalman_ekf_k5` | pre584 | 2.156 / 2.260 (SLOWER) | +52.5% | 1.879 / 1.982 (SLOWER) | +44.6% | x86 1.88/1.98 vs arm64 2.16/2.26 (-28 pp) |
| P12a | `ewridge_conformal_multi` | pre584 | 0.713 / 0.689 (FASTER) | -42.5% | 0.489 / 0.484 (FASTER) | -41.6% | bigger win on x86 (0.49/0.48 vs arm64 0.71/0.69) |
| P4 | `bandit_linucb_k4_nodecay` | pre584 | 1.115 / 1.089 (level) | +40.5% | 0.957 / 0.957 (FASTER) | +37.4% | x86 FASTER both (0.96/0.96) vs arm64 level |
| P1 | `expectile_window` | pre584 | 1.193 / 1.123 (SLOWER) | +10.7% | 1.054 / 1.054 (SLOWER) | +7.5% | x86 1.05/1.05 vs arm64 1.19/1.12 (-10 pp) |
| P3 | `kalman_ukf_scalar_k5` | pre584 | 1.326 / 1.350 (SLOWER) | +18.2% | 1.198 / 1.292 (SLOWER) | +15.4% | x86 1.20/1.29 vs arm64 1.33/1.35 (-9 pp) |
| P9 | `dcc` | pre584 | 0.885 / 0.841 (FASTER) | -13.9% | 0.765 / 0.777 (FASTER) | -14.3% | bigger win on x86 (0.76/0.78 vs arm64 0.89/0.84) |
| P7 | `hmm_k20` | pre584 | 1.559 / 1.573 (SLOWER) | +45.5% | 1.472 / 1.461 (SLOWER) | +44.6% | x86 1.47/1.46 vs arm64 1.56/1.57 (-10 pp) |
| P7 | `dist_fit_normal` | pre584 | 1.151 / 1.153 (SLOWER) | +17.1% | 1.066 / 1.059 (level) | +16.3% | smaller slowdown x86 1.07/1.06 vs arm64 1.15/1.15 (wide a-ctl) |
| P9 | `realized` | pre584 | 1.180 / 1.169 (SLOWER) | +13.6% | 1.099 / 1.101 (SLOWER) | +13.6% | x86 1.10/1.10 vs arm64 1.18/1.17 (-7 pp) |
| P7 | `dist_fit_jsu` | pre584 | 1.750 / 1.765 (SLOWER) | +71.8% | 1.673 / 1.673 (SLOWER) | +59.7% | x86 1.67/1.67 vs arm64 1.75/1.76 (-8 pp) |
| P3 | `kalman_ekf_k20` | pre584 | 1.421 / 1.440 (SLOWER) | +18.4% | 1.354 / 1.346 (SLOWER) | +15.8% | x86 1.35/1.35 vs arm64 1.42/1.44 (-8 pp) |
| P2 | `bocpd_full` | v200 | 1.669 / 1.690 (SLOWER) | +61.0% | 1.607 / 1.629 (SLOWER) | +66.1% | x86 1.61/1.63 vs arm64 1.67/1.69 (-6 pp) |
| P7 | `dist_fit_ged` | pre584 | 1.114 / 1.112 (SLOWER) | +3.9% | 1.055 / 1.057 (SLOWER) | -1.3% | x86 1.06/1.06 vs arm64 1.11/1.11 (-6 pp) |
| P2 | `corrchange_monitor_w2500` | v200 | 0.974 / 0.944 (no (a FASTER)) | -18.3% | 0.918 / 0.919 (FASTER) | +4.8% | x86 FASTER both (0.92/0.92) vs arm64 no (a FASTER) |
| P3 | `kalman_ukf_merwe_k5` | pre584 | 1.252 / 1.313 (SLOWER) | +13.7% | 1.200 / 1.231 (SLOWER) | +12.6% | x86 1.20/1.23 vs arm64 1.25/1.31 (-7 pp) |
| P2 | `corrchange_window_w100` | v200 | 0.930 / 0.948 (no (d FASTER)) | -17.5% | 0.882 / 0.878 (FASTER) | -15.5% | x86 FASTER both (0.88/0.88) vs arm64 no (d FASTER) |
| P12a | `ewridge_hc2_k20` | pre584 | 1.052 / 1.046 (SLOWER) | +5.0% | 1.019 / 1.023 (level) | +0.0% | x86 1.02/1.02 (level) vs arm64 1.05/1.05 SLOWER |
| P1 | `scale_expectile_by_history_large` | pre584 | 0.973 / 0.986 (level) | +10.2% | 0.966 / 0.970 (FASTER) | +7.0% | x86 FASTER both (0.97/0.97) vs arm64 level |
| P6 | `ewridge_k20` | v200 | 0.944 / 0.960 (level/faster) | -8.1% | 0.940 / 0.936 (FASTER) | -9.7% | x86 FASTER both (0.94/0.94) vs arm64 level/faster |

## 3. Full per-case tables by P-part (all 247 frozen cases)

### P1: GLM (`glm`, `expectile`) (12 cases)

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `glm_poisson_k4` | pre584 | 2.232 / 2.237 (SLOWER) | +86.9% | 548.2 / 558.7 | 2.360 (0.98-1.02) / 2.280 (0.96-0.98) | **SLOWER** | 3,337.8 -> 6,136.1 (+83.8%) | 1.1->1.1 / 0.0->0.0 / 37.0->69.4 | `glm::factor_ridged` (16.8%) | **platform worse**: x86 2.36/2.28 vs arm64 2.23/2.24 (+9 pp) |
| `scale_glm_by_history_large` | pre584 | 1.978 / 1.999 (SLOWER) | +82.2% | 1,143.3 / 1,129.1 | 2.091 (0.99-1.01) / 2.033 (0.98-1.02) | **SLOWER** | 7,339,236 -> 13,387,267 (+82.4%) | 1,464->1,550 / 1->1 / 114,492->200,169 | `glm::factor_ridged` (23.0%) | agree (SLOWER) |
| `glm_poisson_k9` | pre584 | 1.934 / 2.009 (SLOWER) | +83.7% | 1,341.0 / 1,338.9 | 2.041 (0.99-1.02) / 2.004 (0.98-1.01) | **SLOWER** | 8,792.2 -> 16,103 (+83.1%) | 1.7->1.8 / 0.0->0.0 / 138.5->232.4 | `glm::factor_ridged` (23.7%) | agree (SLOWER) |
| `glm_k20` | pre584 | 1.978 / 1.941 (SLOWER) | +91.0% | 5,184.2 / 5,168.6 | 1.963 (1.00-1.01) / 1.942 (0.99-1.00) | **SLOWER** | 38,477 -> 72,844 (+89.3%) | 3.1->3.3 / 0.0->0.0 / 401.5->707.0 | `glm::factor_ridged` (27.4%) | agree (SLOWER) |
| `glm_tweedie15_k20` | pre584 | 1.910 / 1.962 (SLOWER) | +90.6% | 5,186.5 / 5,181.8 | 1.938 (0.99-1.00) / 1.916 (0.99-1.01) | **SLOWER** | 38,623 -> 72,932 (+88.8%) | 3.5->3.9 / 0.0->0.0 / 401.0->704.5 | `glm::factor_ridged` (27.4%) | agree (SLOWER) |
| `glm_binomial_k20` | pre584 | 1.951 / 1.911 (SLOWER) | +90.2% | 5,105.6 / 5,100.1 | 1.923 (0.99-1.01) / 1.905 (0.99-1.00) | **SLOWER** | 38,483 -> 72,569 (+88.6%) | 3.2->3.2 / 0.0->0.0 / 398.0->703.1 | `glm::factor_ridged` (27.5%) | agree (SLOWER) |
| `scale_glm_by_history_small` | pre584 | 1.322 / 1.370 (SLOWER) | +24.1% | 2,263.6 / 2,259.1 | 1.380 (1.00-1.00) / 1.362 (0.99-1.02) | **SLOWER** | 25,017,294 -> 31,350,799 (+25.3%) | 206,093->214,542 / 1->6 / 251,659->357,349 | `<glm::Glm as model::OnlineModel>::step_row_into` (13.2%) | agree (SLOWER) |
| `expectile_window` | pre584 | 1.193 / 1.123 (SLOWER) | +10.7% | 42,094.0 / 42,168.3 | 1.054 (0.99-1.00) / 1.054 (0.98-1.00) | **SLOWER** | 790,123 -> 849,676 (+7.5%) | 2,177.8->2,057.2 / 0.0->0.0 / 4,619.6->4,881.4 | `<expectile::Fit>::wls` (11.5%) | platform better: x86 1.05/1.05 vs arm64 1.19/1.12 (-10 pp) |
| `glm_gamma_inverse_k20` | pre584 | 1.004 / 1.003 (level) | +2.5% | 2,758.8 / 2,761.6 | 1.035 (0.98-1.00) / 1.035 (0.99-1.00) | **SLOWER** | 38,128 -> 39,709 (+4.1%) | 3.1->3.1 / 0.0->0.0 / 400.6->386.4 | `glm::factor_ridged` (25.2%) | **platform worse**: x86 SLOWER both (1.04/1.03); arm64 level |
| `scale_expectile_by_history_small` | pre584 | 1.042 / 1.035 (SLOWER) | +13.7% | 941.5 / 935.2 | 1.034 (0.99-1.01) / 1.035 (0.97-1.00) | **SLOWER** | 13,593,524 -> 14,880,843 (+9.5%) | 194,065->222,400 / 1->1 / 147,658->158,735 | `<expectile::Expectile>::step_row` (13.9%) | agree (SLOWER) |
| `expectile_k20` | pre584 | 1.056 / 1.021 (no (d only)) | +8.4% | 2,634.8 / 2,621.6 | 1.025 (1.00-1.00) / 1.022 (0.99-1.00) | level | 37,700 -> 40,489 (+7.4%) | 3.0->3.0 / 0.0->0.0 / 347.0->349.1 | `expectile::chol_factor_floor::<true>` (20.1%) | agree (level) |
| `scale_expectile_by_history_large` | pre584 | 0.973 / 0.986 (level) | +10.2% | 495.3 / 492.6 | 0.966 (0.98-1.02) / 0.970 (0.99-1.04) | **FASTER** | 6,785,044 -> 7,258,044 (+7.0%) | 1,426->1,423 / 1->1 / 99,032->98,039 | `<expectile::Expectile>::step_row` (17.7%) | platform better: x86 FASTER both (0.97/0.97) vs arm64 level |

### P2: Change points (`bocpd`, drift detectors, `corrchange`) (15 cases)

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `bocpd` | v200 | 1.988 / 1.963 (SLOWER) | +102.4% | 2,002.0 / 1,977.8 | 2.108 (0.99-1.00) / 2.071 (0.97-1.02) | **SLOWER** | 10,843 -> 23,909 (+120.5%) | 1.4->13.3 / 0.0->0.0 / 65.4->80.5 | `<bocpd::Bocpd>::log_predictive_student` (20.7%) | **platform worse**: x86 2.11/2.07 vs arm64 1.99/1.96 (+11 pp) |
| `bocpd_clock_hazard` | pre584 | 1.881 / 1.879 (SLOWER) | +105.8% | 2,164.2 / 2,149.1 | 2.096 (0.97-1.03) / 2.075 (0.73-1.00) | **SLOWER** | 11,846 -> 25,815 (+117.9%) | 1.5->5.7 / 0.0->0.0 / 61.3->87.4 | `<bocpd::Bocpd>::log_predictive_student` (19.7%) | **platform worse**: x86 2.10/2.08 vs arm64 1.88/1.88 (+21 pp) |
| `bocpd_nb_hazard` | pre584 | 1.850 / 1.911 (SLOWER) | +102.3% | 1,976.9 / 1,958.9 | 1.984 (0.97-1.01) / 1.983 (0.68-1.01) | **SLOWER** | 11,528 -> 24,041 (+108.5%) | 1.5->3.9 / 0.0->0.0 / 58.4->80.7 | `<bocpd::Bocpd>::log_predictive_student` (19.7%) | **platform worse**: x86 1.98/1.98 vs arm64 1.85/1.91 (+10 pp) |
| `bocpd_full` | v200 | 1.669 / 1.690 (SLOWER) | +61.0% | 2,105.4 / 2,113.8 | 1.607 (0.99-1.01) / 1.629 (0.99-1.02) | **SLOWER** | 16,363 -> 27,172 (+66.1%) | 3.2->7.3 / 0.0->0.0 / 126.4->179.0 | `__ieee754_log_fma` (6.9%) | platform better: x86 1.61/1.63 vs arm64 1.67/1.69 (-6 pp) |
| `corrchange_window_clock` | pre584 | 1.076 / 1.159 (SLOWER) | +7.3% | 4,360.2 / 4,385.7 | 1.068 (1.00-1.00) / 1.082 (0.99-1.01) | **SLOWER** | 74,079 -> 79,393 (+7.2%) | 24.0->37.7 / 0.0->0.0 / 420.2->424.4 | `<corrchange::CorrChange>::read_into` (23.7%) | agree (SLOWER) |
| `drift_adwin` | pre584 | 0.992 / 1.036 (level) | +1.6% | 516.0 / 522.3 | 1.026 (0.99-1.03) / 1.037 (0.97-1.59) | level | 6,025.5 -> 6,156.3 (+2.2%) | 22.7->25.8 / 0.0->0.0 / 25.9->19.1 | `stream::run_instance` (7.4%) | agree (level) |
| `drift_page_hinkley` | pre584 | 0.960 / 1.010 (level) | +0.1% | 483.8 / 493.4 | 1.020 (0.97-1.03) / 0.974 (0.57-1.54) | level | 5,750.6 -> 5,752.3 (+0.0%) | 22.2->23.9 / 0.0->0.0 / 23.2->16.5 | `stream::run_instance` (7.9%) | agree (level) |
| `bref_ewridge_k5` | pre584 | 1.005 / 1.021 (level) | +0.0% | 452.6 / 463.4 | 1.009 (0.98-1.01) / 1.076 (0.58-1.09) | level | 5,491.8 -> 5,496.7 (+0.1%) | 22.3->23.0 / 0.0->0.0 / 20.7->14.7 | `stream::run_instance` (7.5%) | agree (level) |
| `drift_kswin` | pre584 | 0.979 / 0.990 (level) | +0.0% | 2,055.8 / 2,023.3 | 1.003 (0.99-1.01) / 0.994 (0.99-1.32) | level | 14,750 -> 14,753 (+0.0%) | 23.1->26.6 / 0.0->0.0 / 137.5->127.6 | `core::slice::sort::unstable::quicksort::quick...` (12.9%) | agree (level) |
| `drift_cusum` | pre584 | 0.960 / 1.010 (level) | +0.1% | 471.4 / 482.8 | 1.003 (0.96-1.01) / 1.054 (0.93-1.81) | level | 5,747.2 -> 5,748.8 (+0.0%) | 22.2->23.9 / 0.0->0.0 / 22.0->17.0 | `stream::run_instance` (8.0%) | agree (level) |
| `drift_ddm` | pre584 | 0.960 / 1.020 (level) | +0.1% | 473.3 / 482.4 | 1.001 (0.98-1.01) / 1.018 (0.86-1.40) | level | 5,754.3 -> 5,760.7 (+0.1%) | 22.0->24.1 / 0.0->0.0 / 22.0->15.9 | `stream::run_instance` (7.9%) | agree (level) |
| `drift_eddm` | pre584 | 0.950 / 1.010 (level) | +0.1% | 482.0 / 488.3 | 0.998 (0.98-1.04) / 1.057 (0.67-1.39) | level | 5,736.0 -> 5,741.9 (+0.1%) | 22.1->24.1 / 0.0->0.0 / 21.6->16.4 | `stream::run_instance` (7.9%) | agree (level) |
| `bocpd_noprune` | pre584 | 1.003 / 0.973 (level) | +0.0% | 19,642.4 / 19,619.1 | 0.997 (0.99-1.00) / 0.997 (0.99-1.00) | level | 253,961 -> 254,197 (+0.1%) | 2,566.5->2,560.6 / 0.0->0.0 / 247.1->252.0 | `<bocpd::Bocpd>::log_predictive_student` (23.2%) | agree (level) |
| `corrchange_monitor_w2500` | v200 | 0.974 / 0.944 (no (a FASTER)) | -18.3% | 337.1 / 336.3 | 0.918 (0.99-1.00) / 0.919 (0.98-1.00) | **FASTER** | 4,376.9 -> 4,588.9 (+4.8%) | 126.6->68.2 / 0.0->0.1 / 1.7->1.6 | `<corrchange::CorrChange>::monitor_pair::<&[f64]>` (44.1%) | platform better: x86 FASTER both (0.92/0.92) vs arm64 no (a FASTER) |
| `corrchange_window_w100` | v200 | 0.930 / 0.948 (no (d FASTER)) | -17.5% | 816.5 / 811.9 | 0.882 (0.99-1.00) / 0.878 (0.99-1.02) | **FASTER** | 15,115 -> 12,773 (-15.5%) | 2.8->3.2 / 0.0->0.0 / 44.5->47.6 | `<corrchange::CorrChange>::window_corr_flat` (23.4%) | platform better: x86 FASTER both (0.88/0.88) vs arm64 no (d FASTER) |

### P3: State space (`kalman` linear, smoother, EKF, UKF, extras) (10 cases)

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `kalman_ekf_k5` | pre584 | 2.156 / 2.260 (SLOWER) | +52.5% | 503.0 / 497.7 | 1.879 (0.99-1.01) / 1.982 (0.97-1.04) | **SLOWER** | 4,166.1 -> 6,025.2 (+44.6%) | 1.1->1.1 / 0.0->0.0 / 24.5->33.4 | `<kalman::Kalman>::step_nonlinear` (23.7%) | platform better: x86 1.88/1.98 vs arm64 2.16/2.26 (-28 pp) |
| `kalman_ekf_k20` | pre584 | 1.421 / 1.440 (SLOWER) | +18.4% | 1,024.9 / 1,025.9 | 1.354 (0.99-1.02) / 1.346 (0.99-1.02) | **SLOWER** | 12,702 -> 14,704 (+15.8%) | 3.1->3.3 / 0.0->0.0 / 46.5->52.0 | `<kalman::Kalman>::step_nonlinear` (27.4%) | platform better: x86 1.35/1.35 vs arm64 1.42/1.44 (-8 pp) |
| `kalman_ukf_scalar_k20` | pre584 | 1.218 / 1.234 (SLOWER) | +12.5% | 984.6 / 978.8 | 1.207 (0.98-1.02) / 1.228 (0.64-1.01) | **SLOWER** | 12,959 -> 14,439 (+11.4%) | 3.1->3.3 / 0.0->0.0 / 47.8->48.8 | `<kalman::Kalman>::step_nonlinear` (23.9%) | agree (SLOWER) |
| `kalman_ukf_merwe_k5` | pre584 | 1.252 / 1.313 (SLOWER) | +13.7% | 654.8 / 661.7 | 1.200 (0.95-1.02) / 1.231 (0.99-1.02) | **SLOWER** | 7,862.0 -> 8,849.9 (+12.6%) | 1.1->1.1 / 0.0->0.0 / 75.7->83.9 | `kalman::nonlinear::eval_ukf` (17.8%) | platform better: x86 1.20/1.23 vs arm64 1.25/1.31 (-7 pp) |
| `kalman_ukf_scalar_k5` | pre584 | 1.326 / 1.350 (SLOWER) | +18.2% | 384.8 / 380.4 | 1.198 (0.99-1.01) / 1.292 (0.60-1.18) | **SLOWER** | 4,435.8 -> 5,121.0 (+15.4%) | 1.1->1.1 / 0.0->0.0 / 24.1->30.7 | `<kalman::Kalman>::step_nonlinear` (15.1%) | platform better: x86 1.20/1.29 vs arm64 1.33/1.35 (-9 pp) |
| `kalman_ukf_merwe_k20` | pre584 | 1.106 / 1.107 (SLOWER) | +6.1% | 3,224.6 / 3,205.2 | 1.108 (0.99-1.01) / 1.108 (0.99-1.01) | **SLOWER** | 51,269 -> 54,583 (+6.5%) | 3.1->5.5 / 0.0->0.0 / 328.5->339.7 | `kalman::nonlinear::eval_ukf` (42.2%) | agree (SLOWER) |
| `kalman` | v200 | 1.051 / 1.107 (no (d only)) | +6.9% | 711.6 / 710.7 | 1.038 (0.97-1.00) / 1.052 (0.98-1.01) | **SLOWER** | 11,556 -> 11,746 (+1.6%) | 3.0->3.0 / 0.0->0.0 / 87.0->83.3 | `<kalman::Kalman as model::OnlineModel>::step_...` (13.0%) | **platform worse**: x86 SLOWER both (1.04/1.05); arm64 no (d only) |
| `kalman_prior_loglik_mahal_k20` | pre584 | 1.047 / 1.086 (SLOWER (marg.)) | +5.9% | 735.8 / 732.4 | 1.052 (0.95-1.03) / 1.011 (0.66-1.48) | level | 11,465 -> 12,238 (+6.7%) | 3.1->3.1 / 0.0->0.0 / 76.3->85.3 | `<kalman::Kalman as model::OnlineModel>::step_...` (12.8%) | agree (wide ctl): x86 1.05/1.01 matches; aligned ctl 0.66-1.48 |
| `kalman_smooth_k5` | pre584 | 0.996 / 1.007 (level) | +0.3% | 3,091.6 / 3,091.6 | 1.023 (0.99-1.01) / 1.007 (0.97-1.02) | level | 44,887 -> 45,334 (+1.0%) | 4.2->6.0 / 0.0->0.0 / 422.2->439.6 | `<pulp::x86::v3::V3>::vectorize::imp::<<pulp::...` (23.8%) | agree (level) |
| `kalman_smooth_k20` | pre584 | 1.010 / 0.993 (level) | +0.1% | 33,977.9 / 34,263.0 | 0.991 (0.99-1.00) / 1.002 (0.99-1.01) | level | 526,550 -> 527,065 (+0.1%) | 1,025.2->1,039.2 / 0.0->0.0 / 2,324.7->2,228.8 | `<pulp::x86::v3::V3>::vectorize::imp::<<pulp::...` (21.2%) | agree (level) |

### P4: Decisions, trees, forests, and KRLS (`bandit`, Hoeffding trees, HST, RCF, `krls`) (15 cases)

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `bandit_eps_greedy_k21` | pre584 | 3.829 / 3.846 (SLOWER) | +653.2% | 5,099.2 / 5,081.0 | 4.183 (1.00-1.00) / 4.128 (0.86-1.14) | **SLOWER** | 12,436 -> 91,764 (+637.9%) | 3.5->3.6 / 0.0->0.0 / 80.2->1,467.5 | `<bandit::Factor>::read` (29.7%) | **platform worse**: x86 4.18/4.13 vs arm64 3.83/3.85 (+32 pp) |
| `bandit_linucb_k21` | pre584 | 2.607 / 2.569 (SLOWER) | +245.8% | 5,240.1 / 5,211.8 | 2.635 (1.00-1.01) / 2.599 (0.85-1.01) | **SLOWER** | 24,122 -> 92,405 (+283.1%) | 3.5->3.7 / 0.0->0.0 / 155.0->1,463.0 | `<bandit::Factor>::read` (29.5%) | agree (SLOWER) |
| `bandit_thompson_k21` | pre584 | 2.177 / 2.093 (SLOWER) | +171.7% | 6,334.5 / 6,325.9 | 2.134 (0.99-1.01) / 2.131 (0.83-1.01) | **SLOWER** | 31,556 -> 100,727 (+219.2%) | 3.6->4.1 / 0.0->0.0 / 197.7->1,504.9 | `<bandit::Factor>::read` (27.1%) | agree (SLOWER) |
| `bandit_eps_greedy_k21_nodecay` | pre584 | 2.043 / 2.013 (SLOWER) | +301.1% | 2,240.2 / 2,225.7 | 2.066 (1.00-1.00) / 2.032 (0.91-1.01) | **SLOWER** | 9,557.9 -> 38,058 (+298.2%) | 3.5->3.8 / 0.0->0.0 / 76.3->581.5 | `<bandit::Factor>::read` (23.9%) | agree (SLOWER) |
| `bandit_linucb_k4` | pre584 | 1.655 / 1.567 (SLOWER) | +106.0% | 599.8 / 598.8 | 1.586 (0.99-1.00) / 1.580 (0.99-1.00) | **SLOWER** | 3,926.0 -> 8,314.0 (+111.8%) | 1.3->1.3 / 0.0->0.0 / 22.0->57.0 | `bandit::forward` (13.1%) | agree (SLOWER) |
| `htc_at_cap` | pre584 | 1.385 / 1.399 (SLOWER) | +54.3% | 1,787.4 / 1,791.6 | 1.387 (0.99-1.01) / 1.398 (1.00-1.03) | **SLOWER** | 13,671 -> 17,919 (+31.1%) | 97.2->72.9 / 0.0->0.0 / 58.0->82.2 | `libm::math::log2::log2` (18.2%) | agree (SLOWER) |
| `bandit_linucb_k21_nodecay` | pre584 | 1.311 / 1.308 (SLOWER) | +61.3% | 2,381.7 / 2,368.9 | 1.291 (0.99-1.01) / 1.283 (1.00-1.01) | **SLOWER** | 21,244 -> 38,699 (+82.2%) | 3.5->3.6 / 0.0->0.0 / 151.3->583.3 | `<bandit::Factor>::read` (23.5%) | agree (SLOWER) |
| `bandit_thompson_k21_nodecay` | pre584 | 1.232 / 1.235 (SLOWER) | +48.4% | 3,470.6 / 3,469.5 | 1.230 (1.00-1.00) / 1.217 (0.80-1.01) | **SLOWER** | 28,678 -> 47,021 (+64.0%) | 3.7->4.2 / 0.0->0.0 / 188.9->625.2 | `<bandit::Factor>::read` (19.3%) | agree (SLOWER) |
| `hst` | pre584 | 1.012 / 1.003 (level) | +1.0% | 606.0 / 599.8 | 1.044 (0.98-1.01) / 1.012 (0.88-1.02) | level | 4,355.0 -> 4,384.1 (+0.7%) | 163.9->155.7 / 0.0->0.0 / 45.5->45.5 | `<hst::HalfSpaceTrees>::score_of` (33.8%) | agree (level) |
| `hoeffding_tree_regressor` | pre584 | 1.003 / 1.035 (level) | +7.0% | 196.3 / 197.1 | 1.025 (0.95-1.04) / 1.042 (0.62-1.00) | level | 1,953.0 -> 2,055.4 (+5.2%) | 2.1->2.7 / 0.0->0.0 / 8.4->7.2 | `<hoeffding_tree_regressor::HoeffdingTreeRegre...` (28.6%) | agree (level) |
| `krls` | pre584 | 0.998 / 0.999 (level) | +0.4% | 3,967.1 / 3,952.2 | 1.002 (0.99-1.00) / 1.001 (0.99-1.01) | level | 59,142 -> 59,320 (+0.3%) | 135.0->146.3 / 0.0->0.0 / 268.2->272.2 | `krls::ald::givens_rank1_update` (44.6%) | agree (level) |
| `krls_sliding` | pre584 | 1.011 / 1.006 (level) | +0.0% | 83,377.7 / 83,421.5 | 1.001 (0.99-1.01) / 1.004 (0.99-1.01) | level | 1,013,934 -> 1,014,076 (+0.0%) | 16,585->16,582 / 0.0->0.0 / 2,300.5->2,259.9 | `<krls::window::WindowState>::drop_oldest` (31.9%) | agree (level) |
| `rcf` | pre584 | 0.995 / 1.004 (level) | +0.0% | 47,700.4 / 47,830.4 | 1.000 (0.99-1.01) / 1.000 (1.00-1.02) | level | 436,226 -> 436,257 (+0.0%) | 3,899.7->3,897.5 / 0.0->0.0 / 3,198.5->3,307.6 | `<rcf::CutTree>::box_up` (28.8%) | agree (level) |
| `bandit_linucb_k4_nodecay` | pre584 | 1.115 / 1.089 (level) | +40.5% | 346.9 / 346.4 | 0.957 (1.00-1.01) / 0.957 (0.99-1.16) | **FASTER** | 3,448.0 -> 4,738.0 (+37.4%) | 1.3->1.3 / 0.0->0.0 / 22.4->29.3 | `bandit::forward` (15.3%) | platform better: x86 FASTER both (0.96/0.96) vs arm64 level |
| `hoeffding_tree_classifier` | pre584 | 0.753 / 0.785 (FASTER) | -17.8% | 606.3 / 606.4 | 0.764 (1.00-1.01) / 0.762 (0.95-1.03) | **FASTER** | 9,822.5 -> 7,484.4 (-23.8%) | 1.5->1.5 / 0.0->0.0 / 17.4->23.5 | `<hoeffding_tree_classifier::HoeffdingTreeClas...` (25.8%) | agree (FASTER) |

### P5: Time series (`ar`, `sarima`, `holt`, `spectral`, `vector_ar`) (10 cases)

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `holt_seasonal_mul_damped` | pre584 | 1.453 / 1.383 (SLOWER) | +51.1% | 135.7 / 135.7 | 1.568 (0.99-1.01) / 1.573 (0.61-1.01) | **SLOWER** | 1,318.2 -> 1,758.2 (+33.4%) | 0.5->0.5 / 0.0->0.0 / 1.1->2.1 | `exp2` (15.5%) | **platform worse**: x86 1.57/1.57 vs arm64 1.45/1.38 (+15 pp) |
| `holt` | v200 | 1.370 / 1.370 (SLOWER) | +38.9% | 47.7 / 47.7 | 1.511 (1.00-1.01) / 1.515 (1.00-1.00) | **SLOWER** | 535.0 -> 670.0 (+25.2%) | 0.4->0.4 / 0.0->0.0 / 0.0->0.0 | `<holt::Holt as model::OnlineModel>::step_row_...` (30.9%) | **platform worse**: x86 1.51/1.51 vs arm64 1.37/1.37 (+14 pp) |
| `holt_seasonal_add` | pre584 | 1.021 / 1.014 (level) | +21.6% | 74.7 / 74.4 | 1.229 (0.98-1.03) / 1.220 (0.65-1.00) | **SLOWER** | 981.2 -> 1,192.2 (+21.5%) | 0.5->0.5 / 0.0->0.0 / 1.1->1.1 | `<holt::Holt>::learn` (15.6%) | **platform worse**: x86 SLOWER both (1.23/1.22) vs arm64 level (1.02/1.01) |
| `ar` | pre584 | 1.259 / 1.278 (SLOWER) | +27.2% | 1,130.1 / 1,128.9 | 1.194 (1.01-1.03) / 1.292 (0.97-1.02) | **SLOWER** | 9,899.5 -> 12,255 (+23.8%) | 2.0->7.8 / 0.0->0.0 / 68.6->99.5 | `<ar::Ar as model::OnlineModel>::step_row_into` (3.5%) | agree (SLOWER) |
| `holt_h5` | pre584 | 1.096 / 1.097 (level (wide ctl)) | +10.6% | 66.2 / 66.4 | 1.094 (0.99-1.00) / 1.094 (0.64-1.01) | **SLOWER** | 928.0 -> 1,008.0 (+8.6%) | 0.5->0.5 / 0.0->0.0 / 1.0->2.0 | `<holt::Holt as model::OnlineModel>::step_row_...` (21.3%) | **platform worse**: x86 SLOWER both (1.09/1.09); arm64 level (wide ctl) |
| `holt_3targets_misses` | pre584 | 1.141 / 1.120 (SLOWER) | +10.3% | 94.2 / 94.0 | 1.081 (0.99-1.00) / 1.083 (0.98-1.00) | **SLOWER** | 1,197.4 -> 1,310.2 (+9.4%) | 1.0->1.0 / 0.0->0.0 / 3.0->2.4 | `<holt::Holt as model::OnlineModel>::step_row_...` (35.1%) | agree (SLOWER) |
| `vector_ar` | pre584 | 1.080 / 1.075 (borderline (6r yes/12r no)) | +4.8% | 2,548.5 / 2,502.1 | 1.077 (0.99-1.01) / 1.070 (0.99-1.02) | **SLOWER** | 26,208 -> 27,597 (+5.3%) | 56.1->85.6 / 0.0->0.0 / 351.3->392.9 | `<vector_ar::VectorAr as model::OnlineModel>::...` (5.1%) | **platform worse**: x86 SLOWER both (1.08/1.07); arm64 borderline (6r yes/12r no) |
| `spectral` | pre584 | 1.088 / 1.067 (no (a only)) | +6.1% | 221.2 / 218.9 | 1.076 (0.73-1.01) / 1.070 (0.90-1.09) | **SLOWER** | 3,116.4 -> 3,361.4 (+7.9%) | 0.4->0.4 / 0.0->0.0 / 8.8->8.8 | `<spectral::Spectral as model::OnlineModel>::s...` (16.9%) | **platform worse**: x86 SLOWER both (1.08/1.07); arm64 no (a only) |
| `spectral_lombscargle` | pre584 | 1.058 / 0.960 (level) | +4.2% | 322.6 / 320.3 | 1.050 (0.99-1.01) / 1.038 (0.95-1.00) | **SLOWER** | 4,229.4 -> 4,460.4 (+5.5%) | 0.6->0.6 / 0.0->0.0 / 12.0->9.8 | `<spectral::Spectral>::power_into` (24.0%) | **platform worse**: x86 SLOWER both (1.05/1.04); arm64 level |
| `sarima` | pre584 | 0.564 / 0.548 (FASTER) | -39.7% | 531.1 / 540.4 | 0.568 (0.99-1.01) / 0.578 (0.91-1.01) | **FASTER** | 13,920 -> 8,416.6 (-39.5%) | 0.4->0.4 / 0.0->0.0 / 77.8->29.0 | `<sarima::est::Rings>::keep` (9.8%) | agree (FASTER) |

### P6: 2.0.0 models and CC5 spread (`v200` -> `v210`) (28 cases)

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `bank_seqtest_groups` | v200 | 1.124 / 1.134 (SLOWER) | +13.9% | 1,424.5 / 1,401.7 | 1.290 (0.80-1.09) / 1.246 (0.92-1.03) | **SLOWER** | 9,657.4 -> 11,094 (+14.9%) | 177.2->225.1 / 0.0->0.0 / 16.6->22.3 | `__memcpy_avx_unaligned_erms` (5.5%) | **platform worse**: x86 1.29/1.25 vs arm64 1.12/1.13 (+14 pp) |
| `ewridge_k5` | v200 | 1.153 / 1.130 (SLOWER) | +13.6% | 152.1 / 154.1 | 1.126 (1.00-1.02) / 1.137 (0.99-1.02) | **SLOWER** | 2,120.0 -> 2,389.3 (+12.7%) | 1.1->1.2 / 0.0->0.0 / 7.8->3.9 | `<ewridge::EwRidge as model::OnlineModel>::ste...` (7.2%) | agree (SLOWER) |
| `bank_ewridge_k5_groups` | v200 | 1.146 / 1.132 (SLOWER) | +9.3% | 2,881.6 / 2,674.3 | 1.119 (0.94-1.10) / 1.258 (0.82-1.01) | **SLOWER** | 14,727 -> 16,310 (+10.8%) | 305.2->375.3 / 0.0->0.0 / 47.8->51.7 | `__memcpy_avx_unaligned_erms` (4.4%) | agree (SLOWER) |
| `seqtest` | v200 | 1.100 / 1.082 (no (1 layout/set)) | +9.0% | 29.7 / 29.8 | 1.110 (0.96-1.05) / 1.114 (0.96-1.06) | **SLOWER** | 395.4 -> 422.4 (+6.8%) | 0.4->0.4 / 0.0->0.0 / 1.0->3.0 | `<seqtest::SeqTest as model::OnlineModel>::ste...` (21.2%) | **platform worse**: x86 SLOWER both (1.11/1.11); arm64 no (1 layout/set) |
| `ftrl` | v200 | 1.102 / 1.102 (SLOWER) | +5.8% | 245.4 / 244.9 | 1.089 (1.00-1.03) / 1.090 (1.00-1.01) | **SLOWER** | 3,512.6 -> 3,753.6 (+6.9%) | 3.0->3.0 / 0.0->0.0 / 3.5->4.0 | `<ftrl::Ftrl as model::OnlineModel>::step_row_...` (28.5%) | agree (SLOWER) |
| `lasso_k20` | v200 | 1.061 / 1.058 (SLOWER (pre584)) | +6.6% | 828.2 / 828.8 | 1.070 (0.99-1.00) / 1.103 (0.98-1.01) | **SLOWER** | 12,683 -> 13,816 (+8.9%) | 3.1->3.1 / 0.0->0.0 / 94.8->109.9 | `lasso::descend` (24.3%) | agree (SLOWER) |
| `marginal` | v200 | 1.048 / 1.061 (level) | +4.5% | 52.3 / 52.4 | 1.041 (0.99-1.00) / 1.048 (1.00-1.03) | **SLOWER** | 827.0 -> 858.0 (+3.7%) | 2.9->2.9 / 0.0->0.0 / 1.0->1.0 | `<marginal::Marginal as model::OnlineModel>::s...` (29.5%) | **platform worse**: x86 SLOWER both (1.04/1.05); arm64 level |
| `sgd_huber_refit` | v200 | 1.042 / 1.025 (level) | +5.2% | 2,088.5 / 2,072.8 | 1.033 (0.97-1.01) / 1.037 (0.99-1.01) | **SLOWER** | 31,324 -> 32,482 (+3.7%) | 362.6->390.7 / 0.0->0.0 / 95.2->89.0 | `huber_refit::wls` (13.3%) | **platform worse**: x86 SLOWER both (1.03/1.04); arm64 level |
| `bank_seqtest` | v200 | 1.101 / 1.112 (SLOWER) | +7.5% | 184.3 / 186.9 | 1.105 (0.62-1.64) / 1.109 (0.76-1.12) | level | 2,060.0 -> 2,255.1 (+9.5%) | 17.0->17.8 / 0.0->0.0 / 4.3->3.9 | `stream::run_instance` (14.0%) | agree (wide ctl): x86 1.10/1.11 matches; aligned ctl 0.76-1.12 |
| `huber_k20_sum` | v200 | level | - | 377.1 / 365.3 | 1.040 (0.99-1.01) / 1.007 (0.99-1.04) | level | 6,303.4 -> 6,193.3 (-1.7%) | 4.1->4.7 / 0.0->0.0 / 51.8->53.7 | `ewcov::rank_one_lower_rows` (12.4%) | agree (level) |
| `audit_continuous` | v200 | 1.028 / 1.025 (level) | +4.2% | 67.4 / 67.8 | 1.038 (0.97-1.01) / 0.987 (0.99-1.04) | level | 846.9 -> 882.8 (+4.2%) | 0.4->0.4 / 0.0->0.0 / 3.3->4.3 | `<audit::ColumnAudit>::add` (17.1%) | agree (level) |
| `huber_k20_sets` | v200 | level | - | 486.6 / 478.3 | 1.030 (0.94-1.01) / 1.021 (0.99-1.07) | level | 7,910.1 -> 7,841.7 (-0.9%) | 6.0->7.6 / 0.0->0.0 / 69.7->70.5 | `ewcov::rank_one_lower_rows` (9.8%) | agree (level) |
| `huber_k20` | v200 | level | -2.4% | 367.0 / 355.6 | 1.029 (0.91-1.02) / 0.996 (0.97-1.01) | level | 6,140.3 -> 6,058.2 (-1.3%) | 4.3->5.2 / 0.0->0.0 / 50.3->52.4 | `ewcov::rank_one_lower_rows` (12.7%) | agree (level) |
| `sgd` | v200 | level | +3.4% | 161.1 / 163.1 | 1.028 (0.99-1.03) / 1.032 (0.62-1.01) | level | 2,438.0 -> 2,617.0 (+7.3%) | 2.9->2.9 / 0.0->0.0 / 3.4->3.0 | `<sgd::Sgd as model::OnlineModel>::step_row_into` (17.5%) | agree (level) |
| `sgd_huber` | v200 | 1.048 / 1.050 (no (1 layout)) | +3.0% | 192.0 / 192.3 | 1.015 (1.00-1.01) / 1.014 (0.99-1.01) | level | 2,782.7 -> 2,933.7 (+5.4%) | 3.0->3.0 / 0.0->0.0 / 6.8->3.6 | `<sgd::Sgd as model::OnlineModel>::step_row_into` (16.5%) | agree (level) |
| `rls` | v200 | 0.950 / 0.997 (level) | +1.9% | 517.1 / 517.8 | 1.013 (0.99-1.01) / 1.012 (1.00-1.00) | level | 7,194.0 -> 7,297.0 (+1.4%) | 2.9->2.9 / 0.0->0.0 / 51.0->54.0 | `rls::fold::<true>` (37.1%) | agree (level) |
| `ewridge_gram_t10` | v200 | 1.011 / 1.038 (level) | +4.4% | 1,918.9 / 1,917.2 | 1.011 (0.99-1.01) / 1.014 (1.00-1.00) | level | 13,390 -> 13,832 (+3.3%) | 90.7->89.9 / 0.0->0.0 / 47.8->49.5 | `gaps::accumulate::{closure#3}` (7.5%) | agree (level) |
| `huber_k20_refit` | v200 | level | +1.7% | 3,102.8 / 3,097.1 | 1.008 (0.98-1.01) / 1.007 (1.00-1.01) | level | 48,028 -> 48,174 (+0.3%) | 299.4->313.6 / 0.0->0.0 / 155.6->157.2 | `<robust::Robust>::replay` (7.8%) | agree (level) |
| `clock_float` | v200 | level | - | 6.5 / 6.5 | 1.003 (1.00-1.00) / 1.003 (0.97-1.01) | level | 103.0 -> 102.0 (-1.0%) | 0.3->0.3 / 0.0->0.0 / 0.0->0.0 | `<clock::ClockState>::advance_stamped` (77.4%) | agree (level) |
| `bank_ewridge_k5` | v200 | 1.121 / 1.109 (SLOWER) | +7.3% | 456.5 / 458.0 | 1.000 (0.53-1.00) / 1.146 (0.58-1.05) | level | 5,192.2 -> 5,543.5 (+6.8%) | 21.7->23.3 / 0.1->0.1 / 19.0->15.1 | `stream::run_instance` (7.4%) | agree (wide ctl): x86 1.00/1.15 matches; aligned ctl 0.58-1.05 |
| `ew_cov` | v200 | level | - | 584.5 / 583.1 | 0.996 (0.99-1.02) / 1.008 (1.00-1.01) | level | 8,370.0 -> 8,260.0 (-1.3%) | 2.9->2.9 / 0.0->0.0 / 37.5->38.0 | `<ewcov::lower::LowerTriangle>::upper_rows_map...` (11.6%) | agree (level) |
| `pa` | v200 | 0.865 / 0.859 (FASTER) | -11.7% | 148.5 / 146.8 | 0.987 (0.99-1.01) / 0.969 (0.96-1.00) | level | 2,140.0 -> 2,012.2 (-6.0%) | 2.9->2.9 / 0.0->0.0 / 2.0->5.0 | `<pa::Pa as model::OnlineModel>::step_row_into` (18.0%) | **platform worse**: win lost on x86 (0.99/0.97 vs arm64 0.86/0.86) |
| `clock_temporal` | v200 | level | - | 13.0 / 13.0 | 0.983 (1.00-1.00) / 0.983 (1.00-1.00) | level | 218.0 -> 217.0 (-0.5%) | 0.3->0.3 / 0.0->0.0 / 0.0->0.0 | `<clock::ClockState>::step_any_stamped` (45.6%) | agree (level) |
| `quantile` | v200 | 0.959 / 0.966 (FASTER) | -5.9% | 965.7 / 959.7 | 0.982 (1.00-1.01) / 0.977 (0.99-1.01) | level | 14,524 -> 13,946 (-4.0%) | 10.9->12.8 / 0.0->0.0 / 73.3->72.0 | `<robust::Robust as model::OnlineModel>::step_...` (5.2%) | **platform worse**: win smaller/level on x86 (0.98/0.98 vs arm64 0.96/0.97) |
| `marginal_bins_huber` | v200 | level | - | 231.9 / 239.2 | 0.981 (0.99-1.01) / 1.024 (0.99-1.01) | level | 3,711.9 -> 3,739.9 (+0.8%) | 3.3->3.2 / 0.0->0.0 / 5.0->5.9 | `margbins::update_cells_huber` (18.8%) | agree (level) |
| `ewridge_k20` | v200 | 0.944 / 0.960 (level/faster) | -8.1% | 359.6 / 356.1 | 0.940 (0.96-1.01) / 0.936 (0.96-1.00) | **FASTER** | 6,654.3 -> 6,010.1 (-9.7%) | 5.4->7.4 / 0.0->0.0 / 54.9->52.4 | `ewcov::rank_one_lower_rows` (12.8%) | platform better: x86 FASTER both (0.94/0.94) vs arm64 level/faster |
| `quantile_refit` | v200 | 0.933 / 0.938 (FASTER) | -6.8% | 3,363.9 / 3,376.5 | 0.931 (0.97-1.00) / 0.945 (0.99-1.01) | **FASTER** | 46,880 -> 43,729 (-6.7%) | 406.8->375.2 / 0.0->0.0 / 178.9->173.2 | `<robust::Robust>::refit_quantile` (8.7%) | agree (FASTER) |
| `ewridge_k200` | v200 | 0.945 / 0.956 (FASTER) | -8.8% | 16,046.4 / 15,653.1 | 0.919 (0.99-1.01) / 0.894 (0.99-1.00) | **FASTER** | 296,957 -> 262,470 (-11.6%) | 5,446.7->5,465.6 / 0.0->0.0 / 638.2->630.4 | `ewcov::rank_one_lower_rows` (23.4%) | agree (FASTER) |

### P7: Latent classes and distributions (`hmm`, `gmm`, `kmeans`, `micro`, `ew_class`, `dist_fit`) (17 cases)

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `dist_fit_jsu` | pre584 | 1.750 / 1.765 (SLOWER) | +71.8% | 4,679.6 / 4,669.3 | 1.673 (1.00-1.01) / 1.673 (0.99-1.00) | **SLOWER** | 20,552 -> 32,827 (+59.7%) | 0.6->0.7 / 0.0->0.0 / 67.9->90.8 | `libm::math::exp::exp` (26.1%) | platform better: x86 1.67/1.67 vs arm64 1.75/1.76 (-8 pp) |
| `hmm_k20` | pre584 | 1.559 / 1.573 (SLOWER) | +45.5% | 4,087.3 / 4,097.9 | 1.472 (0.99-1.00) / 1.461 (0.99-1.01) | **SLOWER** | 33,676 -> 48,695 (+44.6%) | 11.3->56.4 / 0.0->0.0 / 142.4->272.4 | `<hmm::Hmm>::learn_stabilized` (13.1%) | platform better: x86 1.47/1.46 vs arm64 1.56/1.57 (-10 pp) |
| `hmm` | v200 | 1.300 / 1.318 (SLOWER) | +36.0% | 726.3 / 735.6 | 1.374 (0.97-1.01) / 1.422 (0.98-1.03) | **SLOWER** | 6,765.0 -> 9,218.6 (+36.3%) | 0.9->0.9 / 0.0->0.0 / 32.7->63.3 | `<solve::FactorWork>::factor_shrunk_plus` (5.5%) | **platform worse**: x86 1.37/1.42 vs arm64 1.30/1.32 (+9 pp) |
| `hmm_spherical` | pre584 | 1.105 / 1.133 (SLOWER) | +10.0% | 257.5 / 259.0 | 1.141 (0.99-1.01) / 1.078 (0.66-1.00) | **SLOWER** | 3,347.9 -> 3,675.5 (+9.8%) | 1.1->1.1 / 0.0->0.0 / 13.2->12.9 | `__ieee754_log_fma` (5.6%) | agree (SLOWER) |
| `hmm_smooth_lag` | pre584 | 1.004 / 1.006 (level) | +4.0% | 1,052.5 / 1,045.2 | 1.064 (0.98-1.01) / 1.044 (0.99-1.02) | **SLOWER** | 12,344 -> 12,704 (+2.9%) | 2.0->1.3 / 0.0->0.0 / 81.7->81.4 | `<hmm::smooth::HmmSmoother>::backward_step` (6.8%) | **platform worse**: x86 SLOWER both (1.06/1.04) vs arm64 level (1.00/1.01) |
| `dist_fit_ged` | pre584 | 1.114 / 1.112 (SLOWER) | +3.9% | 7,246.2 / 7,280.3 | 1.055 (1.00-1.00) / 1.057 (1.00-1.01) | **SLOWER** | 62,142 -> 61,354 (-1.3%) | 0.9->0.6 / 0.0->0.0 / 100.8->108.7 | `special::gamma::ln_gamma` (52.7%) | platform better: x86 1.06/1.06 vs arm64 1.11/1.11 (-6 pp) |
| `dist_fit_normal` | pre584 | 1.151 / 1.153 (SLOWER) | +17.1% | 102.8 / 101.9 | 1.066 (0.98-1.01) / 1.059 (1.01-1.22) | level | 1,117.5 -> 1,299.5 (+16.3%) | 0.6->0.6 / 0.0->0.0 / 0.7->0.7 | `<dist_fit::DistFit>::read_into` (10.2%) | platform better: smaller slowdown x86 1.07/1.06 vs arm64 1.15/1.15 (wide a-ctl) |
| `kmeans_fixed_centers` | pre584 | 1.010 / 1.010 (level) | +2.0% | 123.7 / 123.8 | 1.025 (1.00-1.02) / 1.036 (0.63-1.01) | level | 2,060.8 -> 2,089.8 (+1.4%) | 1.1->1.1 / 0.0->0.0 / 13.5->10.5 | `<cluster::summary::FeatureMoments>::absorb` (14.5%) | agree (level) |
| `kmeans` | v200 | 1.010 / 1.010 (level) | +3.4% | 206.8 / 205.9 | 1.024 (0.99-1.00) / 1.022 (0.99-1.01) | level | 3,163.8 -> 3,271.8 (+3.4%) | 1.0->1.0 / 0.0->0.0 / 29.8->23.5 | `<cluster::kmeans::KMeans as model::OnlineMode...` (9.8%) | agree (level) |
| `dist_fit_t` | pre584 | 1.014 / 1.031 (level) | +1.4% | 2,424.2 / 2,427.6 | 1.017 (1.00-1.02) / 0.992 (0.97-1.12) | level | 17,209 -> 17,525 (+1.8%) | 0.6->0.7 / 0.0->0.0 / 55.0->54.7 | `libm::math::pow::pow` (12.0%) | agree (level) |
| `micro` | v200 | 1.010 / 1.010 (level) | +1.9% | 106.2 / 107.9 | 1.010 (0.99-1.01) / 1.023 (0.99-1.03) | level | 1,815.6 -> 1,839.4 (+1.3%) | 0.9->1.0 / 0.0->0.0 / 8.7->9.2 | `<cluster::summary::FeatureMoments>::absorb` (16.5%) | agree (level) |
| `dist_fit_skewt` | pre584 | 1.021 / 1.004 (level) | +1.0% | 8,054.0 / 8,057.8 | 1.006 (0.99-1.00) / 1.009 (0.99-1.00) | level | 54,556 -> 55,423 (+1.6%) | 0.6->0.8 / 0.0->0.0 / 169.9->177.1 | `libm::math::pow::pow` (12.9%) | agree (level) |
| `ew_class_priors` | pre584 | 1.010 / 1.010 (level) | +0.3% | 2,672.9 / 2,666.2 | 0.997 (0.98-1.00) / 1.000 (0.65-1.03) | level | 37,362 -> 37,450 (+0.2%) | 44.2->38.0 / 0.0->0.0 / 251.3->256.5 | `faer::linalg::triangular_solve::solve_lower_t...` (6.1%) | agree (level) |
| `gmm_diag_k4` | pre584 | 1.022 / 1.021 (level) | +2.3% | 279.5 / 279.5 | 0.979 (0.99-1.04) / 1.002 (0.98-1.00) | level | 4,527.3 -> 4,393.1 (-3.0%) | 1.1->1.1 / 0.0->0.0 / 27.8->20.0 | `__ieee754_log_fma` (16.0%) | agree (level) |
| `gmm_full_k4` | pre584 | 0.962 / 0.959 (level) | -2.6% | 964.4 / 968.2 | 0.955 (0.95-1.04) / 1.101 (0.82-1.22) | level | 16,879 -> 16,444 (-2.6%) | 9.1->7.6 / 0.0->0.0 / 165.1->155.5 | `_int_malloc` (10.3%) | agree (level) |
| `ew_class` | v200 | 0.888 / 0.888 (FASTER) | -15.5% | 2,673.0 / 2,661.8 | 0.905 (0.99-1.00) / 0.933 (0.97-1.02) | **FASTER** | 41,606 -> 37,422 (-10.1%) | 32.9->59.9 / 0.0->0.0 / 255.4->256.2 | `faer::linalg::triangular_solve::solve_lower_t...` (6.1%) | agree (FASTER) |
| `dist_fit_nig` | pre584 | 0.681 / 0.678 (FASTER) | -35.4% | 38,980.8 / 38,962.4 | 0.720 (1.00-1.00) / 0.721 (1.00-1.01) | **FASTER** | 335,041 -> 214,619 (-35.9%) | 0.6->0.6 / 0.0->0.0 / 483.1->344.2 | `special::bessel::bessel_k01e` (64.1%) | agree (FASTER) |

### P8: Multivariate (`dependence`, `deco`, `ew_cov` shrinkage, `pca`, `rcov`) (21 cases)

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `dependence` | pre584 | 1.267 / 1.274 (SLOWER) | +21.1% | 44,234.9 / 44,277.3 | 1.279 (0.98-1.00) / 1.268 (0.93-1.00) | **SLOWER** | 379,799 -> 455,237 (+19.9%) | 786.5->968.7 / 0.0->0.0 / 3,671.2->4,174.7 | `dependence::mi::mi_from_slice` (19.2%) | agree (SLOWER) |
| `pca_oja` | pre584 | 1.065 / 1.082 (SLOWER) | +12.6% | 292.4 / 292.7 | 1.128 (1.00-1.01) / 1.127 (0.79-1.01) | **SLOWER** | 3,503.0 -> 3,976.0 (+13.5%) | 3.0->3.1 / 0.0->0.0 / 14.0->14.1 | `<streampca::StreamPca as model::OnlineModel>:...` (16.0%) | agree (SLOWER) |
| `pca_ccipca` | pre584 | 1.056 / 1.066 (no (a only)) | +12.0% | 345.8 / 344.7 | 1.099 (0.99-1.01) / 1.094 (0.94-1.09) | **SLOWER** | 3,757.0 -> 4,228.0 (+12.5%) | 3.0->3.1 / 0.0->0.0 / 14.0->15.0 | `<streampca::StreamPca as model::OnlineModel>:...` (13.7%) | **platform worse**: x86 SLOWER both (1.10/1.09); arm64 no (a only) |
| `deco` | v200 | 1.112 / 1.126 (SLOWER) | +10.1% | 291.5 / 293.7 | 1.072 (0.96-1.00) / 1.111 (0.97-1.06) | **SLOWER** | 3,006.0 -> 3,332.3 (+10.9%) | 2.9->2.9 / 0.0->0.0 / 3.0->4.1 | `<deco::Deco>::row_into` (13.7%) | agree (SLOWER) |
| `pca` | pre584 | 1.039 / 1.038 (SLOWER) | +6.7% | 654.8 / 652.4 | 1.053 (0.99-1.00) / 1.039 (0.98-1.21) | **SLOWER** | 7,251.9 -> 7,720.9 (+6.5%) | 2.9->2.9 / 0.0->0.0 / 37.3->32.6 | `<streampca::StreamPca as model::OnlineModel>:...` (23.0%) | agree (SLOWER) |
| `ew_cov_oas` | pre584 | 1.000 / 1.037 (no (a only)) | +2.8% | 156.0 / 155.6 | 1.049 (1.00-1.00) / 1.051 (0.69-1.02) | **SLOWER** | 2,430.0 -> 2,499.0 (+2.8%) | 1.2->1.2 / 0.0->0.0 / 9.0->15.0 | `<ewcov::EwCovModel>::predict_into` (9.5%) | **platform worse**: x86 SLOWER both (1.05/1.05); arm64 no (a only) |
| `dep_xi` | pre584 | 1.034 / 1.040 (no (a only)) | +4.7% | 7,879.2 / 7,997.0 | 1.042 (0.89-1.01) / 1.037 (0.90-1.12) | **SLOWER** | 91,452 -> 94,707 (+3.6%) | 86.0->67.6 / 0.0->0.0 / 478.0->503.1 | `dependence::ranks::spearman_and_xi_from_sample` (11.0%) | **platform worse**: x86 SLOWER both (1.04/1.04); arm64 no (a only) |
| `dep_mi` | pre584 | 1.015 / 1.009 (level) | +5.3% | 17,947.8 / 17,951.7 | 1.039 (1.00-1.00) / 1.038 (1.00-1.01) | **SLOWER** | 174,726 -> 180,023 (+3.0%) | 122.2->162.9 / 0.0->0.0 / 2,663.8->2,672.8 | `dependence::mi::mi_from_slice` (40.9%) | **platform worse**: x86 SLOWER both (1.04/1.04); arm64 level |
| `ew_cov_fixed_shrink` | pre584 | 1.036 / 1.023 (no (d only)) | +2.5% | 141.4 / 141.1 | 1.033 (1.00-1.00) / 1.033 (1.00-1.01) | **SLOWER** | 2,216.0 -> 2,272.0 (+2.5%) | 1.2->1.2 / 0.0->0.0 / 8.0->11.9 | `<ewcov::EwCovModel>::predict_into` (10.5%) | **platform worse**: x86 SLOWER both (1.03/1.03); arm64 no (d only) |
| `ew_cov_lw_k5` | pre584 | 0.982 / 1.019 (level) | +2.6% | 198.8 / 199.9 | 1.043 (0.99-1.01) / 0.954 (0.62-1.00) | level | 3,210.0 -> 3,289.0 (+2.5%) | 1.1->1.1 / 0.0->0.0 / 17.0->19.0 | `<shrink::Fourth>::learn` (10.6%) | agree (level) |
| `ew_cov_k5` | pre584 | 1.058 / 1.057 (SLOWER) | +3.5% | 118.1 / 118.3 | 1.035 (0.99-1.01) / 1.037 (0.72-1.34) | level | 1,760.0 -> 1,814.0 (+3.1%) | 1.0->1.0 / 0.0->0.0 / 5.0->6.0 | `<ewcov::EwCovModel>::predict_into` (13.1%) | agree (wide ctl): x86 1.04/1.04 matches; aligned ctl 0.72-1.34 |
| `dep_spearman` | pre584 | level | +1.3% | 7,843.9 / 7,884.2 | 1.034 (0.89-1.02) / 1.003 (0.91-1.12) | level | 96,623 -> 97,055 (+0.4%) | 89.8->64.4 / 0.0->0.0 / 479.9->510.1 | `dependence::ranks::centered_avg_ranks` (17.7%) | agree (level) |
| `ew_cov_lw` | pre584 | level | +0.6% | 900.0 / 893.6 | 1.025 (0.98-1.00) / 1.015 (0.76-1.01) | level | 13,772 -> 13,851 (+0.6%) | 3.0->3.0 / 0.0->0.0 / 96.0->90.0 | `<shrink::Fourth>::learn` (15.4%) | agree (level) |
| `deco_blocks` | pre584 | 1.006 / 1.011 (level) | +2.4% | 423.0 / 424.0 | 1.016 (0.99-1.01) / 1.011 (0.99-1.02) | level | 5,099.3 -> 5,191.3 (+1.8%) | 3.1->3.1 / 0.0->0.0 / 16.1->20.2 | `<deco::Deco>::row_into` (8.7%) | agree (level) |
| `dep_kendall` | pre584 | 1.046 / 1.009 (no (d only)) | +1.3% | 8,003.1 / 7,975.8 | 1.013 (0.99-1.01) / 1.012 (0.93-1.01) | level | 93,858 -> 94,824 (+1.0%) | 32.7->22.9 / 0.0->0.0 / 511.2->521.3 | `<dependence::ranks::KendallCounters>::update_...` (70.6%) | agree (level) |
| `dep_decay` | pre584 | 1.000 / 0.997 (level) | +5.4% | 27,838.9 / 27,825.2 | 1.012 (1.00-1.00) / 1.012 (0.99-1.00) | level | 286,455 -> 295,304 (+3.1%) | 74.7->127.7 / 0.0->0.0 / 598.2->604.0 | `dependence::mi::mi_from_slice` (51.3%) | agree (level) |
| `ew_cov_raw_loglik` | pre584 | 1.026 / 1.035 (no (a only)) | +1.1% | 385.4 / 398.0 | 0.995 (0.98-1.01) / 1.013 (0.66-1.01) | level | 5,309.0 -> 5,361.0 (+1.0%) | 1.2->1.7 / 0.0->0.0 / 23.0->21.0 | `__ieee754_log_fma` (5.9%) | agree (level) |
| `ew_cov_lags` | v200 | 1.002 / 0.990 (level) | -0.5% | 921.3 / 923.4 | 0.995 (0.99-1.00) / 0.998 (0.99-1.01) | level | 17,697 -> 17,654 (-0.2%) | 29.4->30.4 / 0.0->0.0 / 50.5->53.0 | `<ewlagcov::EwLagCov>::update` (39.0%) | agree (level) |
| `ew_class_lw` | pre584 | level | +0.2% | 3,048.6 / 3,059.9 | 0.987 (0.99-1.01) / 1.004 (0.99-1.01) | level | 43,057 -> 43,180 (+0.3%) | 59.5->83.0 / 0.0->0.0 / 300.1->309.8 | `faer::linalg::triangular_solve::solve_lower_t...` (5.3%) | agree (level) |
| `rcov` | v200 | 1.003 / 1.001 (level) | +0.2% | 1,348.3 / 1,361.8 | 0.982 (0.99-1.00) / 0.997 (0.99-1.01) | level | 24,292 -> 24,320 (+0.1%) | 1,131.1->1,133.2 / 0.0->0.0 / 32.0->30.0 | `rcov::add_lagged_products` (64.0%) | agree (level) |
| `deco_bounded` | pre584 | v210-only | - | 1,343.0 / 1,352.2 | refused at pre584 | v210-only | - -> 13,307 | 3.2 / 0.0 / 15.4 | `<deco::Deco as model::OnlineModel>::step_row_...` (46.0%) | v210-only |

### P9: Volatility and events (`garch`, `dcc`, `realized`, `power_variation`, `hawkes`) (19 cases)

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `realized` | pre584 | 1.180 / 1.169 (SLOWER) | +13.6% | 271.6 / 272.0 | 1.099 (1.00-1.00) / 1.101 (0.69-1.01) | **SLOWER** | 2,646.0 -> 3,005.5 (+13.6%) | 0.7->0.7 / 0.0->0.0 / 9.0->8.0 | `<realized::Realized as model::OnlineModel>::s...` (24.2%) | platform better: x86 1.10/1.10 vs arm64 1.18/1.17 (-7 pp) |
| `garch_h5` | pre584 | 1.023 / 1.037 (level) | +4.2% | 346.6 / 330.6 | 1.078 (1.00-1.05) / 1.071 (0.63-1.05) | **SLOWER** | 4,872.0 -> 5,116.0 (+5.0%) | 0.6->0.6 / 0.0->0.0 / 31.8->26.1 | `_int_free` (9.0%) | **platform worse**: x86 SLOWER both (1.08/1.07) vs arm64 level (1.02/1.04) |
| `power_variation` | pre584 | 1.034 / 1.030 (level) | +3.2% | 857.8 / 858.8 | 1.066 (1.01-1.02) / 1.049 (0.54-1.02) | **SLOWER** | 15,127 -> 15,715 (+3.9%) | 0.7->0.7 / 0.0->0.0 / 49.1->42.2 | `<power_variation::series::Sink>::add` (35.6%) | **platform worse**: x86 SLOWER both (1.07/1.05); arm64 level |
| `hawkes` | pre584 | 1.044 / 1.057 (no (a 6r only)) | +5.7% | 223.3 / 223.8 | 1.037 (0.99-1.00) / 1.044 (0.99-1.01) | **SLOWER** | 3,243.7 -> 3,390.7 (+4.5%) | 0.4->0.4 / 0.0->0.0 / 23.1->26.1 | `hawkes::solve_into` (9.8%) | **platform worse**: x86 SLOWER both (1.04/1.04); arm64 no (a 6r only) |
| `realized_tsrv` | pre584 | 1.145 / 1.131 (SLOWER) | +11.4% | 135.5 / 134.9 | 1.099 (1.05-1.11) / 1.099 (0.94-1.91) | level | 2,535.1 -> 2,746.6 (+8.3%) | 0.8->0.8 / 0.0->0.0 / 15.1->14.8 | `<power_variation::PowerVariation as model::On...` (27.2%) | agree (wide ctl): x86 1.10/1.10 matches; aligned ctl 0.94-1.91 |
| `realized_kernel` | pre584 | 1.075 / 1.037 (no (d only)) | +7.3% | 271.1 / 270.9 | 1.043 (1.06-1.08) / 1.041 (0.94-1.70) | level | 4,935.0 -> 5,192.5 (+5.2%) | 0.8->0.8 / 0.0->0.0 / 8.0->8.0 | `<power_variation::PowerVariation as model::On...` (31.2%) | agree (level) |
| `hawkes_window_events10` | pre584 | 1.022 / 1.019 (level) | +3.6% | 267.4 / 268.1 | 1.028 (0.96-1.03) / 1.035 (0.97-1.44) | level | 4,200.4 -> 4,326.4 (+3.0%) | 0.6->0.6 / 0.0->0.0 / 29.0->34.2 | `hawkes::solve_into` (7.7%) | agree (level) |
| `scale_hawkes_by_history_large` | pre584 | level | +4.2% | 466.5 / 465.7 | 1.023 (0.96-1.01) / 1.017 (0.76-1.49) | level | 5,753,545 -> 5,952,545 (+3.5%) | 2,722->2,667 / 1->1 / 41,124->45,628 | `hawkes::solve_into` (8.3%) | agree (level) |
| `garch` | pre584 | 1.043 / 1.026 (level) | +2.1% | 291.9 / 296.9 | 1.021 (0.99-1.01) / 1.060 (0.97-1.01) | level | 4,279.0 -> 4,464.0 (+4.3%) | 0.4->0.4 / 0.0->0.0 / 26.1->23.1 | `_int_free` (10.3%) | agree (level) |
| `garch_start` | pre584 | 1.014 / 0.980 (level) | +1.5% | 1,243.0 / 1,238.9 | 1.019 (0.99-1.02) / 0.982 (0.61-1.00) | level | 19,826 -> 20,049 (+1.1%) | 0.7->0.7 / 0.0->0.1 / 98.1->94.6 | `<garch::filter::Filter>::predict` (17.0%) | agree (level) |
| `garch_egarch` | pre584 | 1.043 / 1.019 (level) | +2.6% | 762.1 / 774.5 | 1.016 (0.99-1.01) / 1.022 (0.81-1.02) | level | 8,067.2 -> 8,367.2 (+3.7%) | 0.6->0.6 / 0.0->0.0 / 45.4->41.4 | `garch::guard::mean_log_mu` (19.1%) | agree (level) |
| `garch_gjr` | pre584 | 1.000 / 1.010 (level) | +2.6% | 381.7 / 375.9 | 1.012 (0.98-1.02) / 1.022 (0.67-1.03) | level | 5,325.1 -> 5,620.0 (+5.5%) | 0.5->0.6 / 0.0->0.0 / 42.1->43.1 | `_int_free` (7.8%) | agree (level) |
| `garch_skewt` | pre584 | 1.000 / 1.010 (level) | +0.1% | 611.8 / 616.0 | 1.010 (0.99-1.02) / 1.019 (0.98-1.02) | level | 6,964.1 -> 7,296.2 (+4.8%) | 0.6->0.6 / 0.0->0.0 / 69.8->69.1 | `_int_free` (7.6%) | agree (level) |
| `scale_hawkes_by_history_small` | pre584 | level | +4.2% | 464.2 / 470.9 | 1.008 (0.93-1.01) / 1.018 (0.91-1.48) | level | 5,756,184 -> 5,955,184 (+3.5%) | 2,734->2,667 / 1->1 / 40,007->44,525 | `hawkes::solve_into` (8.3%) | agree (level) |
| `garch_figarch` | pre584 | 1.010 / 1.008 (level) | -0.1% | 4,770.7 / 4,761.9 | 1.001 (1.00-1.00) / 1.001 (1.00-1.00) | level | 64,283 -> 64,438 (+0.2%) | 0.6->0.8 / 0.0->0.0 / 38.1->41.2 | `<garch::filter::Filter>::predict` (80.7%) | agree (level) |
| `scale_garch_by_history_small` | pre584 | level | +4.2% | 291.4 / 294.3 | 0.998 (0.98-1.02) / 1.031 (0.99-1.04) | level | 4,266,037 -> 4,451,037 (+4.3%) | 423->421 / 1->1 / 28,156->22,053 | `_int_free` (10.3%) | agree (level) |
| `scale_garch_by_history_large` | pre584 | level | +5.8% | 293.1 / 296.7 | 0.998 (0.99-1.01) / 1.025 (0.99-1.02) | level | 4,266,037 -> 4,451,037 (+4.3%) | 424->421 / 1->1 / 28,252->22,055 | `_int_free` (10.3%) | agree (level) |
| `dcc_margins` | pre584 | 0.968 / 0.935 (no (a FASTER)) | -3.7% | 1,871.1 / 1,847.2 | 0.911 (0.99-1.01) / 0.896 (0.89-1.00) | level | 26,364 -> 24,867 (-5.7%) | 1.0->1.1 / 0.0->0.0 / 297.1->287.7 | `dcc::rows::score_info` (9.0%) | agree (level) |
| `dcc` | pre584 | 0.885 / 0.841 (FASTER) | -13.9% | 791.3 / 805.2 | 0.765 (1.00-1.00) / 0.777 (0.83-1.01) | **FASTER** | 13,957 -> 11,965 (-14.3%) | 0.9->0.9 / 0.0->0.0 / 179.6->165.2 | `dcc::rows::score_info` (18.7%) | platform better: bigger win on x86 (0.76/0.78 vs arm64 0.89/0.84) |

### P10: Window operators (`window_*` and `scale_windows_*`) (18 cases)

Note: in `window_invert_cubic`, Callgrind counts `ERMS` `rep stosb` (`__memset_avx2_unaligned_erms`, 92.4% of Ir) at 1 Ir per zero-filled byte (~8.4 KB/row evaluation buffers, matching `budgets.toml`).

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `window_ewm_mean_running` | pre584 | 1.076 / 1.060 (level (wide ctl)) | +8.3% | 46.0 / 46.3 | 1.053 (0.99-1.02) / 1.042 (0.90-1.46) | level | 586.8 -> 632.7 (+7.8%) | 1.8->1.9 / 0.0->0.0 / 1.0->1.0 | `windows::plain::run_group` (14.3%) | agree (level) |
| `window_ewm_sum_groups10k` | v200 | 1.041 / 1.051 (level) | +4.4% | 219.3 / 219.0 | 1.050 (0.93-1.10) / 1.128 (0.97-1.31) | level | 2,215.2 -> 2,328.1 (+5.1%) | 38.5->45.1 / 0.0->0.0 / 1.8->0.8 | `windows::plain::run_group` (14.8%) | agree (level) |
| `window_ewm_quantile_running` | v200 | 1.028 / 1.016 (level) | +3.0% | 178.0 / 178.5 | 1.033 (0.96-1.02) / 1.020 (0.97-1.19) | level | 2,553.0 -> 2,679.0 (+4.9%) | 2.9->3.0 / 0.0->0.0 / 4.3->6.5 | `<window_quantile::Walk>::arm` (21.6%) | agree (level) |
| `window_ewm_quantile_w10k` | v200 | 1.035 / 1.032 (no (d only)) | +2.6% | 267.8 / 269.1 | 1.023 (0.98-1.01) / 1.018 (0.56-1.02) | level | 4,330.2 -> 4,444.8 (+2.6%) | 4.8->4.9 / 0.0->0.0 / 18.4->17.3 | `<window_quantile::Walk>::arm` (30.6%) | agree (level) |
| `window_clock_step_running` | pre584 | 0.986 / 1.026 (level) | +2.0% | 222.9 / 222.1 | 1.021 (0.99-1.01) / 0.995 (0.93-1.19) | level | 1,733.0 -> 1,760.1 (+1.6%) | 2.6->2.6 / 0.0->0.0 / 2.3->2.3 | `windows_frame::rows::step_increments` (6.9%) | agree (level) |
| `window_invert_cubic` | pre584 | 1.007 / 1.006 (level) | +1.0% | 1,254.8 / 1,245.1 | 0.994 (0.99-1.02) / 1.002 (0.88-1.03) | level | 9,030.4 -> 9,079.1 (+0.5%) | 2.9->3.1 / 0.0->0.0 / 3.6->3.6 | `__memset_avx2_unaligned_erms` (92.4%) | agree (level) |
| `window_ewm_mean_w10k` | v200 | 0.838 / 0.831 (FASTER) | -17.3% | 122.5 / 120.5 | 0.825 (0.91-1.03) / 0.825 (0.99-1.01) | **FASTER** | 2,183.1 -> 1,832.0 (-16.1%) | 4.5->4.5 / 0.0->0.0 / 2.7->3.1 | `__memcpy_avx_unaligned_erms` (9.5%) | agree (FASTER) |
| `window_ewm_sum_w10k` | v200 | 0.740 / 0.721 (FASTER) | -26.9% | 77.3 / 75.1 | 0.814 (0.61-1.02) / 0.807 (1.00-1.02) | **FASTER** | 1,540.2 -> 1,180.4 (-23.4%) | 4.5->4.5 / 0.0->0.0 / 1.7->0.8 | `__memcpy_avx_unaligned_erms` (14.8%) | agree (FASTER) |
| `scale_windows_by_history_large` | v200 | level | +13.0% | I1-only | - | I1-only | 474,872 -> 541,612 (+14.1%) | 1,565->1,776 / 1->1 / 681->725 | `windows::plain::run_group` (14.0%) | I1-only |
| `scale_windows_by_kernels_large` | v200 | 1.011 / 1.031 (level) | +14.9% | I1-only | - | I1-only | 1,892,494 -> 2,097,806 (+10.8%) | 16,133->17,197 / 1->1 / 3,318->3,287 | `windows::plain::run_group` (28.9%) | I1-only |
| `scale_windows_by_history_small` | v200 | level | +13.0% | I1-only | - | I1-only | 484,544 -> 534,675 (+10.3%) | 1,681->2,037 / 5->4 / 995->970 | `windows::plain::run_group` (14.2%) | I1-only |
| `scale_windows_by_kernels_small` | v200 | level | +14.9% | I1-only | - | I1-only | 482,383 -> 531,421 (+10.2%) | 1,524->1,701 / 1->1 / 726->730 | `windows::plain::run_group` (14.3%) | I1-only |
| `scale_windows_by_groups_seen_small` | v200 | level | +6.0% | I1-only | - | I1-only | 760,500 -> 806,208 (+6.0%) | 4,527->4,897 / 7->6 / 1,395->1,447 | `windows::plain::run_group` (11.0%) | I1-only |
| `scale_windows_by_groups_seen_large` | v200 | level | +6.0% | I1-only | - | I1-only | 761,831 -> 806,318 (+5.8%) | 4,518->5,002 / 4->4 / 1,328->1,373 | `windows::plain::run_group` (11.0%) | I1-only |
| `scale_windows_by_rows_held_small` | pre584 | 1.073 / 1.055 (level) | +4.3% | I1-only | - | I1-only | 1,802,854 -> 1,901,573 (+5.5%) | 31,777->34,605 / 1->1 / 603->693 | `windows::plain::run_group` (18.6%) | I1-only |
| `scale_windows_by_rows_held_large` | pre584 | 1.064 / 1.073 (no (d only)) | +4.6% | I1-only | - | I1-only | 14,356,303 -> 15,124,411 (+5.4%) | 264,777->289,107 / 1->1 / 797->834 | `windows::plain::run_group` (18.7%) | I1-only |
| `scale_windows_by_window_mean_small` | v200 | 0.800 / 0.790 (FASTER) | -19.1% | I1-only | - | I1-only | 2,154,380 -> 1,856,788 (-13.8%) | 4,131->4,152 / 1->1 / 2,658->4,048 | `windows::plain::run_group_queue_one_narrow` (8.4%) | I1-only (instr diff) |
| `scale_windows_by_window_mean_large` | v200 | 0.830 / 0.830 (FASTER) | -14.4% | I1-only | - | I1-only | 1,828,685 -> 1,483,142 (-18.9%) | 3,162->3,235 / 1->1 / 2,523->3,910 | `windows::plain::run_group_queue_one_narrow` (10.5%) | I1-only |

### P11a: Held rows, embargo, label clock, and formula targets (5 cases)

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `scale_bank_by_embargo_small` | v200 | 1.085 / 1.091 (no (d only)) | +5.3% | 696.3 / 699.7 | 1.169 (0.97-1.08) / 1.083 (0.99-1.02) | **SLOWER** | 8,304,562 -> 8,685,417 (+4.6%) | 44,539->51,953 / 2->2 / 33,034->29,252 | `stream::run_instance` (8.5%) | **platform worse**: x86 SLOWER both (1.17/1.08); arm64 no (d only) |
| `scale_bank_by_label_clock_small` | v200 | 1.093 / 1.084 (SLOWER) | +5.9% | 935.8 / 951.5 | 1.154 (0.99-1.02) / 1.106 (0.97-1.04) | **SLOWER** | 10,108,780 -> 10,753,856 (+6.4%) | 53,780->60,172 / 2->2 / 44,671->41,364 | `__memcpy_avx_unaligned_erms` (11.5%) | agree (SLOWER) |
| `scale_bank_by_embargo_large` | v200 | 1.094 / 1.083 (SLOWER) | +4.6% | 706.7 / 714.7 | 1.139 (0.98-1.03) / 1.077 (0.98-1.01) | **SLOWER** | 8,370,546 -> 8,750,226 (+4.5%) | 45,090->55,400 / 2->2 / 36,162->30,210 | `stream::run_instance` (8.4%) | agree (SLOWER) |
| `scale_bank_by_label_clock_large` | v200 | 1.052 / 1.047 (SLOWER) | +3.9% | 1,305.0 / 1,305.8 | 1.110 (0.99-1.01) / 1.074 (0.62-1.02) | **SLOWER** | 23,290,132 -> 23,768,425 (+2.1%) | 482,168->494,215 / 2->2 / 46,217->42,913 | `__memcpy_avx_unaligned_erms` (58.7%) | agree (SLOWER) |
| `formula_target_held1k` | v200 | 0.973 / 0.961 (level/a FASTER) | +1.2% | 1,061.2 / 1,086.2 | 1.074 (0.98-1.02) / 1.073 (0.99-1.01) | **SLOWER** | 12,287 -> 12,422 (+1.1%) | 58.6->72.2 / 0.0->0.0 / 50.4->44.5 | `stream::run_instance` (5.9%) | **platform worse**: x86 SLOWER both (1.07/1.07) vs arm64 level/a FASTER (0.97/0.96) |

### P11b: Stream and output plumbing (`bars`, `refresh`, `poll`, bank inputs) (11 cases)

Note: `poll_plain_12` and `poll_arrow_12` Callgrind Ir reflects main-thread framing only (`perf586.rs:1605` omits `pool.install`); I2 wall time measures elapsed time across both threads.

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `poll_arrow_12` | pre584 | 1.034 / 1.035 (level) | +2.9% | 8,433.4 / 8,551.8 | 1.055 (0.98-1.08) / 0.955 (0.80-0.98) | level | 16,638,617 -> 17,224,006 (+3.5%) | 184,072->197,808 / 0->0 / 130,207->137,988 | `malloc_consolidate` (9.8%) | agree (level) |
| `poll_plain_12` | pre584 | 1.039 / 1.041 (no (P6 yes/P11b d)) | +2.8% | 9,081.6 / 9,115.5 | 1.035 (0.93-1.07) / 0.880 (0.73-1.07) | level | 19,642,711 -> 20,311,969 (+3.4%) | 222,872->236,845 / 0->0 / 160,147->169,501 | `malloc_consolidate` (8.9%) | agree (level) |
| `bank_zero_weight_10pct` | pre584 | 1.012 / 1.014 (level) | -0.1% | 455.9 / 467.0 | 1.015 (0.99-1.07) / 1.033 (0.91-1.11) | level | 5,417.5 -> 5,423.9 (+0.1%) | 24.8->23.7 / 0.0->0.0 / 20.9->16.5 | `stream::run_instance` (7.4%) | agree (level) |
| `scale_refresh_by_groups_large` | v200 | level | +2.5% | 192.6 / 191.6 | 1.013 (0.97-1.00) / 1.009 (0.99-1.01) | level | 1,787,680 -> 1,904,884 (+6.6%) | 10,468->11,814 / 2->5 / 3,349->4,316 | `_int_malloc` (7.7%) | agree (level) |
| `scale_refresh_by_groups_small` | v200 | level | +1.9% | 189.1 / 188.6 | 1.012 (0.98-1.00) / 1.016 (0.99-1.30) | level | 1,834,096 -> 1,860,288 (+1.4%) | 10,106->10,258 / 2->5 / 3,751->4,287 | `_int_malloc` (6.5%) | agree (level) |
| `bank_null_target_10pct` | pre584 | 1.014 / 1.007 (level) | -0.1% | 457.3 / 467.8 | 1.005 (1.00-1.06) / 1.037 (0.97-1.36) | level | 5,461.4 -> 5,469.9 (+0.2%) | 22.4->23.1 / 0.0->0.0 / 23.3->15.7 | `stream::run_instance` (7.5%) | agree (level) |
| `scale_refresh_by_history_small` | v200 | level | +2.5% | 445.1 / 444.8 | 1.005 (0.99-1.01) / 1.008 (1.00-1.00) | level | 1,280,736 -> 1,324,795 (+3.4%) | 6,887->6,937 / 2->3 / 2,305->2,430 | `_int_malloc` (6.0%) | agree (level) |
| `scale_refresh_by_history_large` | v200 | level | +2.9% | 448.0 / 446.7 | 1.004 (0.99-1.00) / 0.996 (0.93-1.00) | level | 1,333,425 -> 1,328,463 (-0.4%) | 7,202->7,030 / 2->3 / 2,357->2,551 | `_int_malloc` (6.2%) | agree (level) |
| `bars_volume_groups100` | pre584 | 1.017 / 1.014 (level) | -0.2% | 211.8 / 211.3 | 1.003 (0.99-1.01) / 0.844 (0.67-0.95) | level | 2,226.8 -> 2,163.9 (-2.8%) | 10.6->12.3 / 0.0->0.0 / 2.8->3.5 | `<bars::Bars>::feed` (11.8%) | agree (level) |
| `bars_volume` | pre584 | 1.042 / 1.040 (level) | -0.2% | 374.7 / 372.7 | 0.999 (0.99-1.00) / 0.894 (0.78-0.98) | level | 1,684.0 -> 1,613.8 (-4.2%) | 1.6->1.8 / 0.0->0.0 / 2.2->2.9 | `<bars::Bars>::feed` (15.4%) | agree (level) |
| `bank_ew_cov_wide_t1` | v200 | 1.030 / 1.030 (level) | -3.1% | 955.5 / 956.6 | 0.998 (0.94-1.02) / 0.984 (0.88-1.01) | level | 11,270 -> 11,300 (+0.3%) | 108.3->111.4 / 0.0->0.0 / 39.6->46.5 | `stream::run_instance` (10.9%) | agree (level) |

### P12a: Linear-model features and options (SEs, constraints, QP, conformal, scores, spec tests) (23 cases)

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `ewridge_qp_bounds_k20` | pre584 | 1.344 / 1.310 (SLOWER) | +23.8% | 651.6 / 655.4 | 1.321 (0.97-1.00) / 1.285 (0.58-1.01) | **SLOWER** | 9,261.5 -> 11,358 (+22.6%) | 8.7->14.7 / 0.0->0.0 / 65.7->84.7 | `__memset_avx2_unaligned_erms` (7.3%) | agree (SLOWER) |
| `lasso_window` | pre584 | level | <=+1% | 1,750.5 / 1,762.2 | 1.093 (0.94-1.01) / 1.063 (0.93-1.03) | **SLOWER** | 23,173 -> 24,622 (+6.3%) | 62.9->63.5 / 0.0->0.0 / 173.2->195.8 | `lasso::descend` (22.0%) | **platform worse**: x86 SLOWER both (1.09/1.06); arm64 level |
| `lasso_positive` | pre584 | 1.045 / 1.045 (level) | +5.8% | 816.7 / 824.4 | 1.073 (0.98-1.01) / 1.093 (0.98-1.02) | **SLOWER** | 12,848 -> 13,757 (+7.1%) | 3.6->3.3 / 0.0->0.0 / 94.7->104.9 | `lasso::descend` (23.1%) | **platform worse**: x86 SLOWER both (1.07/1.09); arm64 level |
| `huber_tukey` | pre584 | level | <=+1% | 380.1 / 366.9 | 1.035 (0.99-1.01) / 1.000 (0.98-1.01) | level | 6,025.1 -> 6,089.0 (+1.1%) | 5.0->5.4 / 0.0->0.0 / 51.5->50.2 | `ewcov::rank_one_lower_rows` (12.6%) | agree (level) |
| `ewridge_constraints_k20` | pre584 | level | +3.0% | 451.1 / 445.9 | 1.022 (1.00-1.01) / 1.041 (0.68-1.02) | level | 6,952.3 -> 7,087.1 (+1.9%) | 13.0->13.1 / 0.0->0.0 / 65.5->63.7 | `ewcov::rank_one_lower_rows` (10.8%) | agree (level) |
| `ftrl_standardize` | pre584 | level | <=+1% | 395.2 / 394.1 | 1.022 (0.99-1.02) / 1.028 (0.99-1.01) | level | 5,915.5 -> 6,007.5 (+1.6%) | 3.1->3.1 / 0.0->0.0 / 6.5->7.5 | `<ftrl::Ftrl as model::OnlineModel>::step_row_...` (17.9%) | agree (level) |
| `ewridge_hc2_k20` | pre584 | 1.052 / 1.046 (SLOWER) | +5.0% | 4,532.2 / 4,432.7 | 1.019 (1.00-1.01) / 1.023 (0.98-1.03) | level | 59,147 -> 59,150 (+0.0%) | 510.3->530.3 / 0.0->0.0 / 394.4->391.3 | `<sandwich::Sandwich>::fold` (8.7%) | platform better: x86 1.02/1.02 (level) vs arm64 1.05/1.05 SLOWER |
| `rls_constraints` | pre584 | level | +1.4% | 1,476.3 / 1,469.7 | 1.015 (0.99-1.03) / 1.012 (0.75-1.00) | level | 20,927 -> 20,912 (-0.1%) | 3.2->3.5 / 0.0->0.0 / 167.1->166.2 | `rls::fold::<true>` (12.9%) | agree (level) |
| `ewridge_influence` | pre584 | 1.037 / 1.023 (no (d only)) | +1.5% | 2,676.4 / 2,665.8 | 1.008 (0.98-1.03) / 1.002 (0.99-1.01) | level | 28,286 -> 28,423 (+0.5%) | 100.3->126.1 / 0.0->0.0 / 201.8->186.7 | `_int_free` (3.5%) | agree (level) |
| `bref_ewridge_k5_inf` | pre584 | 1.040 / 1.038 (no (d only)) | +0.7% | 1,206.1 / 1,207.2 | 1.006 (1.01-1.05) / 1.033 (0.97-1.05) | level | 11,424 -> 11,515 (+0.8%) | 37.3->44.8 / 0.0->0.0 / 71.8->70.6 | `stream::run_instance` (3.5%) | agree (level) |
| `ewridge_white` | pre584 | level | <=+1% | 3,161.3 / 3,097.3 | 1.002 (1.00-1.03) / 0.986 (0.71-1.01) | level | 41,265 -> 41,362 (+0.2%) | 148.6->158.9 / 0.0->0.0 / 346.0->342.8 | `solve::factorize_into` (8.0%) | agree (level) |
| `ewridge_evidence` | pre584 | level | +0.6% | 3,067.4 / 3,058.9 | 1.002 (0.99-1.00) / 0.999 (0.99-1.00) | level | 33,855 -> 33,965 (+0.3%) | 28.2->29.6 / 0.0->0.0 / 258.8->260.8 | `<ewridge::EwRidge>::solve_evidence_combo_into` (7.4%) | agree (level) |
| `bref_quantile_k20` | pre584 | level | <=+1% | 3,136.2 / 3,060.1 | 0.997 (0.99-1.01) / 0.994 (0.97-1.01) | level | 43,502 -> 43,470 (-0.1%) | 120.8->128.0 / 0.0->0.0 / 264.4->263.3 | `solve::factorize_into` (7.0%) | agree (level) |
| `bref_ewridge_k20` | pre584 | level | <=+1% | 2,827.8 / 2,767.5 | 0.994 (0.98-1.01) / 1.022 (0.98-1.04) | level | 35,094 -> 35,270 (+0.5%) | 130.2->152.2 / 0.0->0.0 / 281.3->287.0 | `solve::factorize_into` (8.6%) | agree (level) |
| `ewridge_scores_k20` | pre584 | level | <=+1% | 2,909.5 / 2,867.2 | 0.988 (1.00-1.02) / 1.023 (0.98-1.24) | level | 36,117 -> 36,289 (+0.5%) | 148.4->186.9 / 0.0->0.0 / 289.1->291.9 | `solve::factorize_into` (8.4%) | agree (level) |
| `ewridge_arch_lm` | pre584 | 1.025 / 1.025 (level) | +0.4% | 2,124.3 / 2,105.8 | 0.986 (1.00-1.03) / 1.023 (0.98-1.03) | level | 22,215 -> 22,333 (+0.5%) | 85.0->110.8 / 0.0->0.0 / 175.7->172.7 | `solve::factorize_into` (4.9%) | agree (level) |
| `bref_huber_k20` | pre584 | level | <=+1% | 2,511.7 / 2,464.3 | 0.985 (0.97-1.01) / 1.000 (1.00-1.03) | level | 35,679 -> 35,610 (-0.2%) | 66.5->66.0 / 0.0->0.0 / 245.3->249.7 | `solve::factorize_into` (8.6%) | agree (level) |
| `sgd_l1` | pre584 | 0.938 / 0.938 (no (d FASTER)) | -4.9% | 275.4 / 275.9 | 0.921 (1.00-1.02) / 0.889 (0.56-1.00) | level | 5,319.9 -> 4,987.9 (-6.2%) | 3.1->3.1 / 0.0->0.0 / 13.5->13.1 | `<sgd::Sgd>::step_variant_target` (25.6%) | agree (level) |
| `pa_averaged` | pre584 | 0.868 / 0.875 (FASTER) | -18.0% | 166.7 / 166.8 | 0.843 (0.99-1.02) / 0.854 (0.66-1.08) | level | 2,807.9 -> 2,388.2 (-14.9%) | 3.1->3.1 / 0.0->0.0 / 4.0->5.0 | `<pa::Pa as model::OnlineModel>::step_row_into` (15.9%) | agree (wide ctl): aligned ctl 0.66-1.08; ratios match |
| `ewridge_conformal_multi` | pre584 | 0.713 / 0.689 (FASTER) | -42.5% | 7,044.5 / 6,896.7 | 0.489 (0.99-1.00) / 0.484 (0.99-1.01) | **FASTER** | 136,409 -> 79,635 (-41.6%) | 1,061.4->1,093.7 / 0.0->0.0 / 613.0->600.7 | `<conformal_variants::ConformalPRing>::p_value_at` (46.5%) | platform better: bigger win on x86 (0.49/0.48 vs arm64 0.71/0.69) |
| `huber_se_k20` | pre584 | v210-only | - | 3,037.1 / 3,005.1 | refused at pre584 | v210-only | - -> 42,611 | 231.5 / 0.0 / 265.0 | `<sandwich::Sandwich>::fold` (7.7%) | v210-only |
| `quantile_hs_se_k20` | pre584 | v210-only | - | 4,163.3 / 4,071.0 | refused at pre584 | v210-only | - -> 53,668 | 441.1 / 0.0 / 287.4 | `<sandwich::Sandwich>::fold` (6.1%) | v210-only |
| `ewridge_cluster_se` | pre584 | v210-only | - | 3,593.7 / 3,494.1 | refused at pre584 | v210-only | - -> 44,165 | 396.2 / 0.0 / 304.6 | `<sandwich::Sandwich>::fold` (9.6%) | v210-only |

### P13: Sketches, HLL, and isotonic (`ddsketch`, `tdigest`, `audit_hll`, `isotonic`; arm64 P13 not attached) (11 cases)

| case | base | arm64 ratio d / a (counts?) | arm64 instr | x86 v210 ns/row d / a | x86 ratio d (ctl) / a (ctl) | x86 counts? | x86 Ir base -> v210 (vs base) | x86 D1mr / DLmr / Bcm (base -> v210) | x86 top self fn (v210) | platform |
|---|---|---|---:|---:|---|---|---:|---|---|---|
| `isotonic_values_8000` | pre584 | P13 n/a | - | 87.4 / 87.2 | 1.461 (0.98-1.00) / 1.473 (0.98-1.01) | **SLOWER** | 423.2 -> 610.2 (+44.2%) | 3.7->3.7 / 0.0->0.0 / 1.2->1.2 | `<isotonic::Isotonic>::read_into_at` (12.9%) | arm64 P13 n/a |
| `isotonic_values_100` | pre584 | P13 n/a | - | 420.2 / 421.0 | 1.103 (0.96-1.03) / 1.033 (0.93-1.57) | level | 5,894.0 -> 6,109.9 (+3.7%) | 0.8->0.8 / 0.0->0.0 / 92.9->91.7 | `isotonic::fit::pava` (50.7%) | arm64 P13 n/a |
| `audit_hll_window_clock` | pre584 | P13 n/a | - | 261.7 / 263.3 | 1.051 (0.98-1.01) / 0.969 (0.74-1.08) | level | 2,341.5 -> 2,465.9 (+5.3%) | 7.4->7.8 / 0.0->0.0 / 7.9->9.3 | `<audit::hll::HeapEntry<clock::Stamp> as core:...` (9.4%) | arm64 P13 n/a |
| `isotonic_values_1000` | pre584 | P13 n/a | - | 2,831.9 / 2,809.3 | 1.041 (0.99-1.00) / 1.016 (0.99-1.02) | level | 43,598 -> 43,816 (+0.5%) | 507.1->537.3 / 0.0->0.0 / 804.8->802.6 | `isotonic::fit::pava` (65.1%) | arm64 P13 n/a |
| `ddsketch_at_cap` | pre584 | P13 n/a | - | 1,572.3 / 1,842.7 | 1.030 (0.99-1.00) / 1.286 (0.62-1.01) | level | 23,036 -> 26,260 (+14.0%) | 0.7->0.9 / 0.0->0.0 / 8.0->21.1 | `<ddsketch::DdSketch>::reads` (39.4%) | arm64 P13 n/a |
| `audit_hll` | pre584 | P13 n/a | - | 102.4 / 102.0 | 1.026 (0.97-1.02) / 1.015 (0.67-1.06) | level | 1,178.9 -> 1,192.2 (+1.1%) | 0.9->0.9 / 0.0->0.0 / 4.1->4.2 | `<audit::ColumnAudit>::add` (12.7%) | arm64 P13 n/a |
| `audit_hll_window_rows` | pre584 | P13 n/a | - | 161.5 / 161.6 | 1.023 (0.99-1.03) / 1.041 (0.99-1.50) | level | 1,728.2 -> 1,803.7 (+4.4%) | 4.4->4.4 / 0.0->0.0 / 5.8->4.1 | `<audit::ColumnAudit>::add` (8.4%) | arm64 P13 n/a |
| `ddsketch` | pre584 | P13 n/a | - | 1,171.5 / 1,137.1 | 1.020 (0.99-1.00) / 1.077 (1.00-1.00) | level | 16,337 -> 16,977 (+3.9%) | 0.6->0.6 / 0.0->0.0 / 12.0->14.4 | `<ddsketch::DdSketch>::reads` (38.8%) | arm64 P13 n/a |
| `isotonic_values_6000` | pre584 | P13 n/a | - | 15,829.0 / 15,905.4 | 1.017 (0.98-1.01) / 1.002 (0.98-1.02) | level | 367,009 -> 367,274 (+0.1%) | 3,844.3->3,850.7 / 0.0->0.0 / 4,165.5->4,165.3 | `isotonic::fit::pava` (44.8%) | arm64 P13 n/a |
| `isotonic` | pre584 | P13 n/a | - | 1,448.4 / 1,446.4 | 1.011 (1.00-1.01) / 1.014 (0.97-1.00) | level | 18,231 -> 18,446 (+1.2%) | 0.8->1.6 / 0.0->0.0 / 207.0->208.3 | `isotonic::fit::pava` (32.1%) | arm64 P13 n/a |
| `tdigest` | pre584 | P13 n/a | - | 5,405.7 / 5,319.1 | 0.480 (0.99-1.00) / 0.463 (0.99-1.01) | **FASTER** | 125,992 -> 47,865 (-62.0%) | 84.1->62.3 / 0.0->0.0 / 778.5->149.9 | `<tdigest::TDigest>::merged` (33.9%) | arm64 P13 n/a |

### Counted-only `scale_*` cells (I1 Callgrind only; not timed in I2) (32 cases)

Per-block Callgrind counts (`rows = 0` in `cases.tsv`); not timed in I2.

| case | base | x86 Ir v200 | x86 Ir pre584 | x86 Ir v210 | Ir vs base | D1mr base -> v210 | Bcm base -> v210 | top self fn at v210 |
|---|---|---:|---:|---:|---:|---|---|---|
| `scale_ewridge_by_k_small` | v200 | 1,547,043 | 1,693,044 | 1,840,044 | +18.9% | 878 -> 878 | 3,002 -> 2,004 | `<ewridge::EwRidge as model::OnlineModel>::ste...` (9.2%) |
| `scale_ewridge_by_k_large` | v200 | 5,962,043 | 6,108,044 | 6,255,044 | +4.9% | 4,383 -> 4,382 | 62,008 -> 66,004 | `ewcov::rank_one_lower_rows` (28.7%) |
| `scale_ewridge_by_history_small` | v200 | 2,652,431 | 2,709,025 | 2,864,570 | +8.0% | 1,423 -> 1,678 | 10,404 -> 7,150 | `<gaps::Acc>::learn` (6.2%) |
| `scale_ewridge_by_history_large` | v200 | 2,435,079 | 2,515,271 | 2,668,286 | +9.6% | 1,549 -> 1,554 | 8,570 -> 5,583 | `<gaps::Acc>::learn` (6.7%) |
| `scale_huber_by_history_small` | v200 | 2,554,348 | 2,694,913 | 2,765,846 | +8.3% | 1,617 -> 1,644 | 6,998 -> 8,102 | `<robust::Robust as model::OnlineModel>::step_...` (15.4%) |
| `scale_huber_by_history_large` | v200 | 2,399,721 | 2,536,693 | 2,607,643 | +8.7% | 1,566 -> 1,591 | 5,489 -> 6,542 | `<robust::Robust as model::OnlineModel>::step_...` (16.3%) |
| `scale_quantile_by_history_small` | v200 | 4,919,725 | 5,065,719 | 5,156,761 | +4.8% | 1,840 -> 2,112 | 21,393 -> 20,512 | `<robust::Robust as model::OnlineModel>::step_...` (10.6%) |
| `scale_quantile_by_history_large` | v200 | 4,763,660 | 4,905,076 | 4,996,198 | +4.9% | 1,766 -> 1,823 | 19,483 -> 19,490 | `<robust::Robust as model::OnlineModel>::step_...` (10.9%) |
| `scale_sgd_by_k_small` | v200 | 1,538,043 | 1,765,794 | 1,761,044 | +14.5% | 932 -> 920 | 264 -> 3,014 | `<sgd::Sgd as model::OnlineModel>::step_row_into` (20.8%) |
| `scale_sgd_by_k_large` | v200 | 3,067,418 | 3,350,669 | 3,253,044 | +6.1% | 4,438 -> 4,450 | 8,425 -> 6,023 | `<sgd::Sgd>::step_mapped` (18.9%) |
| `scale_ew_cov_by_k_small` | v200 | 1,491,043 | 1,474,044 | 1,527,044 | +2.4% | 915 -> 921 | 5,017 -> 4,013 | `<ewcov::EwCovModel>::predict_into` (14.9%) |
| `scale_ew_cov_by_k_large` | v200 | 17,459,043 | 17,049,044 | 17,103,044 | -2.0% | 4,498 -> 11,963 | 66,035 -> 71,027 | `<ewcov::lower::LowerTriangle>::upper_rows_map...` (14.1%) |
| `scale_ew_cov_by_window_small` | v200 | 3,735,534 | 3,739,953 | 4,026,395 | +7.8% | 3,864 -> 4,415 | 27,931 -> 25,591 | `window::truncated_parts` (12.6%) |
| `scale_ew_cov_by_window_large` | v200 | 3,707,762 | 3,712,753 | 3,998,775 | +7.8% | 3,802 -> 4,319 | 26,149 -> 26,334 | `window::truncated_parts` (12.7%) |
| `scale_marginal_by_k_small` | v200 | 538,043 | 543,044 | 569,044 | +5.8% | 905 -> 910 | 13 -> 10 | `<marginal::Marginal as model::OnlineModel>::s...` (20.6%) |
| `scale_marginal_by_k_large` | v200 | 1,035,043 | 1,040,044 | 1,066,044 | +3.0% | 4,421 -> 4,422 | 2,007 -> 2,009 | `<marginal::Marginal as model::OnlineModel>::s...` (33.3%) |
| `scale_bank_by_groups_seen_small` | v200 | 195,290 | 227,696 | 215,702 | +10.5% | 1,165 -> 2,193 | 1,571 -> 1,360 | `<polars_arrow::bitmap::iterator::TrueIdxIter ...` (18.1%) |
| `scale_bank_by_groups_seen_large` | v200 | 195,784 | 200,601 | 191,254 | -2.3% | 1,320 -> 1,272 | 1,346 -> 1,228 | `<polars_arrow::bitmap::iterator::TrueIdxIter ...` (20.4%) |
| `scale_bank_by_groups_seen_per_call_small` | v200 | 45,865,878 | 49,734,844 | 44,761,174 | -2.4% | 370,277 -> 401,234 | 553,039 -> 521,733 | `_int_free` (8.7%) |
| `scale_bank_by_groups_seen_per_call_large` | v200 | 45,058,713 | 49,495,150 | 45,090,783 | +0.1% | 346,052 -> 402,551 | 549,306 -> 535,903 | `_int_free` (8.6%) |
| `scale_bank_by_history_small` | v200 | 4,921,890 | 5,285,177 | 5,289,127 | +7.5% | 18,501 -> 20,294 | 15,579 -> 15,484 | `stream::run_instance` (7.8%) |
| `scale_bank_by_history_large` | v200 | 4,875,810 | 5,243,653 | 5,244,504 | +7.6% | 24,495 -> 25,246 | 13,832 -> 13,884 | `stream::run_instance` (7.9%) |
| `scale_bank_by_formula_window_small` | v200 | 188,818 | 197,221 | 187,022 | -1.0% | 936 -> 973 | 1,510 -> 1,393 | `<polars_arrow::bitmap::iterator::TrueIdxIter ...` (21.9%) |
| `scale_bank_by_formula_window_large` | v200 | 188,497 | 197,602 | 187,370 | -0.6% | 940 -> 1,000 | 1,530 -> 1,439 | `<polars_arrow::bitmap::iterator::TrueIdxIter ...` (21.9%) |
| `scale_bank_by_specs_small` | v200 | 4,876,928 | 5,244,693 | 5,244,397 | +7.5% | 20,532 -> 21,775 | 14,870 -> 14,960 | `stream::run_instance` (7.8%) |
| `scale_bank_by_specs_large` | v200 | 1,312,337 | 1,360,754 | 1,254,403 | -4.4% | 6,599 -> 6,041 | 5,479 -> 4,109 | `<polars_arrow::bitmap::iterator::TrueIdxIter ...` (26.2%) |
| `scale_bank_by_specs_distinct_small` | v200 | 4,876,647 | 5,243,531 | 5,246,442 | +7.6% | 20,597 -> 21,823 | 14,940 -> 14,949 | `stream::run_instance` (7.8%) |
| `scale_bank_by_specs_distinct_large` | v200 | 1,470,474 | 1,521,969 | 1,416,773 | -3.7% | 7,435 -> 7,234 | 6,248 -> 4,981 | `<polars_arrow::bitmap::iterator::TrueIdxIter ...` (23.2%) |
| `scale_bank_by_specs_mixed_small` | v200 | 660,726 | 689,730 | 623,834 | -5.6% | 3,629 -> 3,350 | 3,955 -> 3,082 | `<polars_arrow::bitmap::iterator::TrueIdxIter ...` (16.4%) |
| `scale_bank_by_specs_mixed_large` | v200 | 5,107,007 | 5,344,236 | 4,781,843 | -6.4% | 28,798 -> 23,311 | 24,235 -> 17,103 | `<polars_arrow::bitmap::iterator::TrueIdxIter ...` (17.2%) |
| `scale_bank_by_specs_per_call_small` | v200 | 37,875,390 | 41,934,903 | 36,932,067 | -2.5% | 305,146 -> 321,446 | 420,013 -> 382,415 | `_int_free` (9.8%) |
| `scale_bank_by_specs_per_call_large` | v200 | 242,191,372 | 264,976,532 | 223,376,722 | -7.8% | 2,408,254 -> 2,411,855 | 2,021,533 -> 1,648,708 | `_int_malloc` (10.0%) |
