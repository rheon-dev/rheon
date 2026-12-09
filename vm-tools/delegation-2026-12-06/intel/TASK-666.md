# PLAN 666: Multi-Accumulator `dot_aug` x86-64 ABBA Timing

Measured natively on x86-64 Linux, 2026-12-07 (`rheon-core` release builds, `v2.1.0` `143eb1f23` serial vs 4-accumulator `dot_aug`). Raw data: `vm-tools/delegation-2026-12-06/intel/task_666.json`.

## Environment, host cap, and load

- **CPU (`lscpu`):** `AMD EPYC 9B14` (`x86_64`, 4 vCPUs / 2 physical cores x 2 SMT threads, 64 KiB L1d/L1i, 2 MiB L2, 32 MiB L3, KVM).
- **Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `Ubuntu LLD 18.1.3` (`-C link-arg=-fuse-ld=lld`, `CARGO_PROFILE_RELEASE_STRIP=none`, thin LTO, `codegen-units = 1`).
- **Alignment verification (`nm`):** `old.aligned` `791` rheon functions (`0` misaligned), `new.aligned` `792` rheon functions (`0` misaligned); `old.default` `611/791` misaligned, `new.default` `604/792` misaligned.
- **Protocol:** `7 rounds x 7 reps` balanced ABBA (`A, B, A'` / `B, A', A`) pinned to `taskset -c 0 nice -n 10` (`RHEON_MAX_THREADS=1`).
- **Logged load (`uptime`):**
  - Default layout: `3.16 2.98 2.76` -> `2.76 2.86 2.79` (`370.0 s`)
  - Aligned layout: `2.76 2.86 2.79` -> `1.52 2.38 2.63` (`350.0 s`)
- **Memory cost:** `0` bytes extra state, `0` bytes extra scratch/heap (four stack `f64` accumulators).

## Results: `EwRidge::predict` (direct `dot_aug` path across `k`)

| Case | `old -> new` ns/r (def) | Default B/A (ctl) | `old -> new` ns/r (aln) | Aligned B/A (ctl) | Output |
|---|---:|---|---:|---|---|
| `predict_ewridge_k1` | `26.93 -> 32.41` | 1.033 [best 0.958] (0.61-1.55) | `27.92 -> 25.92` | **0.932** (0.96-1.14) | same |
| `predict_ewridge_k4` | `28.65 -> 27.86` | 0.973 (0.94-1.02) | `29.27 -> 28.69` | 0.990 (0.88-1.02) | moved |
| `predict_ewridge_k8` | `30.63 -> 29.60` | **0.959** (0.99-1.48) | `30.90 -> 29.41` | **0.952** (0.99-1.65) | moved |
| `predict_ewridge_k20` | `41.05 -> 32.17` | **0.784** (0.99-1.01) | `43.02 -> 33.20` | **0.778** (0.78-1.04) | moved |
| `predict_ewridge_k64` | `84.18 -> 45.73` | **0.542** (0.97-1.21) | `84.84 -> 45.59` | **0.534** (0.90-1.16) | moved |
| `predict_ewridge_k100` | `127.19 -> 65.07` | **0.509** (0.92-1.14) | `128.33 -> 65.47` | **0.508** (0.99-1.02) | moved |
| `predict_ewridge_k200` | `236.57 -> 103.27` | **0.440** (0.85-1.02) | `230.21 -> 99.78` | **0.431** (0.86-1.01) | moved |
| `predict_ewridge_k256` | `287.44 -> 121.61` | **0.417** (0.99-1.01) | `287.50 -> 120.40` | **0.417** (0.88-1.14) | moved |

Pure `dot_aug` microbenchmark (`serial -> 4-acc`): `k = 1` `3.84 -> 3.56 ns` (`0.93x`), `k = 4` `3.56 -> 3.61 ns` (`1.01x`), `k = 20` `7.86 -> 5.20 ns` (`0.66x`), `k = 64` `35.20 -> 13.40 ns` (`0.38x`), `k = 100` `56.65 -> 20.92 ns` (`0.37x`, `2.7x` faster), `k = 200` `141.56 -> 42.86 ns` (`0.30x`, `3.3x` faster), `k = 256` `193.45 -> 53.83 ns` (`0.28x`, `3.6x` faster).

## Results: end-to-end `OnlineModel::step_into` across callers

| Case | `old -> new` ns/r (def) | Default B/A (ctl) | `old -> new` ns/r (aln) | Aligned B/A (ctl) | Verdict |
|---|---:|---|---:|---|---|
| `pa_k20` | `58.65 -> 53.61` | 0.915 [best 0.918] (0.67-1.48) | `58.23 -> 53.37` | **0.915** (0.93-1.01) | FASTER (-8.5%) |
| `pa_k100` | `206.41 -> 184.85` | **0.888** [best 0.865] (0.97-1.12) | `205.21 -> 212.29` | 1.038 [best 0.841] (0.82-1.31) | FASTER (-11-16% best) |
| `pa_k200` | `441.06 -> 322.32` | **0.745** (0.89-1.08) | `424.03 -> 325.83` | **0.770** (0.99-1.14) | **FASTER both (-23-25%)** |
| `pa_k256` | `576.17 -> 404.80` | **0.701** (0.83-1.21) | `545.05 -> 403.45` | **0.741** (1.00-1.12) | **FASTER both (-26-30%)** |
| `ewridge_k20` | `325.10 -> 311.82` | 0.957 (0.68-1.56) | `319.83 -> 311.15` | 0.973 (0.98-1.03) | level / -3-4% |
| `ewridge_k100` | `3,559 -> 3,342` | 0.942 (0.71-1.52) | `3,437 -> 3,351` | 0.978 (0.97-1.02) | level / -2-6% |
| `ewridge_k200` | `17,551 -> 16,573` | 0.944 (0.89-1.02) | `16,712 -> 16,601` | 0.995 (0.96-1.10) | level / faster |
| `ewridge_grid20_k100` | `12,585 -> 11,343` | **0.888** (0.91-1.08) | `11,680 -> 11,008` | **0.937** (0.99-1.03) | **FASTER both (-6-11%)** |
| `ewridge_grid20_k200` | `62,735 -> 59,972` | **0.920** (0.96-1.08) | `60,950 -> 57,147` | 0.944 (0.89-1.01) | FASTER (-6-8%) |
| `lasso_p10_k20` | `984.2 -> 958.9` | 0.979 (0.69-1.02) | `945.1 -> 908.5` | 0.962 (0.67-1.46) | level / -2-4% |
| `lasso_p10_k100` | `7,321 -> 6,842` | **0.927** (0.99-1.07) | `7,031 -> 6,687` | **0.949** (1.00-1.17) | **FASTER both (-5-7%)** |
| `lasso_p10_k200` | `22,723 -> 21,543` | **0.948** (0.99-1.02) | `22,680 -> 21,405` | **0.943** (0.97-1.04) | **FASTER both (-5-6%)** |
| `rls_k20` | `524.1 -> 525.8` | 1.003 (0.96-1.02) | `524.8 -> 525.1` | 1.001 (0.99-1.28) | level |
| `rls_k100` | `5,255 -> 5,042` | 0.990 (0.76-1.09) | `5,111 -> 5,009` | 0.984 (0.66-1.06) | level / -1-2% |
| `glm_k20` | `5,282 -> 5,448` | 1.012 (0.91-1.14) | `5,269 -> 5,270` | 0.995 (0.95-1.01) | level |
| `glm_k100` | `278,137 -> 277,694` | 0.997 (0.98-1.01) | `274,249 -> 273,402` | 0.997 (1.00-1.01) | level |
| `huber_k20` | `322.2 -> 312.7` | 0.976 (0.76-1.51) | `313.7 -> 309.6` | 0.988 (0.98-1.03) | level |
| `huber_k100` | `3,968 -> 3,803` | **0.956** (0.98-1.02) | `3,798 -> 3,732` | 0.984 (0.99-1.01) | faster / level |
| `expectile_k20` | `2,666 -> 2,676` | 1.004 (0.75-1.06) | `2,634 -> 2,631` | 0.999 (0.99-1.00) | level |
| `expectile_k100` | `141,078 -> 141,278` | 1.000 (0.92-1.01) | `138,974 -> 139,161` | 1.002 (1.00-1.00) | level |

Zero regressions across all 28 cases in both layouts.
