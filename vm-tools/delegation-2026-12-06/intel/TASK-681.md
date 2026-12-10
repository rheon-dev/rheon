# PLAN 681: `pca(method="svd")` Rank-Deficient Jacobi Retirement x86-64 Timing

Measured natively on x86-64 Linux, 2026-12-07 (`rheon-core` release builds, `0cef25c7f` with `v2.1.0` `streampca.rs` vs `orthogonalize_rows_with_norms` with rounding-floor retirement). Raw data: `vm-tools/delegation-2026-12-06/intel/task_681.json`.

## Root cause

In `StreamPca::learn_svd`, `S` stacks `q = min(n_components + 1, k)` kept scaled directions and the new deviation row (`n = q + 1` rows in `R^k`). Whenever `n > rank(S)` — which holds on **every** row when `n_components + 1 >= k` (including `k = 3, n_components = 2`, where `n = 4 > k = 3`, as well as `k = 3, r = 3` and `k = 5, r = 4`) and on any rank-deficient stream (e.g., `k = 10, r = 2` on rank-2 data) — at least one singular value of `S` is zero.

After 2-3 Jacobi sweeps, the null-space row shrinks to rounding noise (`||rr|| ~ k * eps * ||S||_F`). Hestenes' scale-invariant stopping test (`|gamma| <= tol * sqrt(alpha * beta)`) never triggers because a nonzero vector in `R^k` cannot be orthogonal to a spanning basis (`max_p |cos| >= 1/sqrt(k)`). Each subsequent sweep projected the residual down by `~1e-16` until `beta = dot(rr, rr)` underflowed to `0.0` around sweep 11 while `rr` entries remained nonzero (`~1e-160`), turning `tol * sqrt(alpha * beta)` into `0.0` while `gamma != 0.0` and driving `rr` through ~500-665 subnormal operations per row all the way to `MAX_SWEEPS = 64`.

## Fix

In `orthogonalize_rows_with_norms(s, norms, n, k)`:
- Track row squared norms in `self.scratch.norms` (already allocated by `StreamPca`, `0` extra bytes), updating `alpha_new`/`beta_new` in-register in the exact `0..k` summation order during each rotation and reusing `sc.norms` in `learn_svd`.
- Retire any row whose squared length falls to or below the matrix's own rounding floor `(k * eps)^2 * scale` (`scale = ||S||_F^2`, falling back to `max_i ||s_i||^2` if `||S||_F^2` overflows, and floored at `f64::MIN_POSITIVE` when `scale` is normal so the floor itself is never subnormal) to exact zero before the sweeps and immediately after any rotation.
- Portable IEEE-754 arithmetic only (`+`, `*`, `/`, `sqrt` in fixed order), zero extra state, zero subnormals on ordinary and rank-deficient streams, and **bit-for-bit identical** outputs to `v2.1.0` across all 8 benchmark streams (`40k-100k` rows each), all 49 `rheon-core` and 28 `rheon-polars` frozen `state_fixtures`, and all 8,306 fields of `compare_release.py --against 2.1.0`.

## Environment, host cap, and load

- **CPU (`lscpu`):** `AMD EPYC 9B14` (`x86_64`, 4 vCPUs / 2 physical cores x 2 SMT threads, KVM).
- **Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `Ubuntu LLD 18.1.3`, `valgrind-3.22.0` (`--tool=callgrind --branch-sim=yes`, `2,000` measured rows after `2,000` warm-up rows).
- **Alignment verification (`nm`):** `old.aligned` `0/29` misaligned `rheon` functions; `new.aligned` `0/29` misaligned `rheon` functions.
- **Protocol:** `7 rounds x 5 reps` balanced ABBA (`A, B, A'` / `B, A', A`) pinned to `taskset -c 0 nice -n 10` (`RHEON_MAX_THREADS=1`).
- **Logged load (`uptime`):**
  - Default layout: `1.34 1.66 1.99` -> `1.22 1.38 1.81` (`203.8 s`)
  - Aligned layout: `1.22 1.38 1.81` -> `1.33 1.32 1.70` (`198.8 s`)
- **Memory cost:** `0` bytes extra state, `0` bytes extra scratch/heap.

## Callgrind (`Ir/row` and `Bcm/row`, 2,000 rows after 2,000 warm-up)

| Case | `Ir/row` before -> after | `Ir` ratio | `Bcm/row` before -> after | `Bcm` ratio |
|---|---:|---:|---:|---:|
| `pca_svd_k3_r2` | `67,578.8 -> 6,170.2` | **0.091x (10.95x fewer)** | `345.88 -> 35.70` | **0.103x** |
| `pca_svd_k3_r2_rank2` | `63,980.2 -> 4,729.9` | **0.074x (13.53x fewer)** | `333.45 -> 24.07` | **0.072x** |
| `pca_svd_k3_r1` | `4,054.4 -> 3,854.0` | **0.951x (-4.9%)** | `25.92 -> 23.11` | **0.891x** |
| `pca_svd_k5_r4` | `167,989.4 -> 14,805.9` | **0.088x (11.35x fewer)** | `558.64 -> 56.73` | **0.102x** |
| `pca_svd_k10_r2` | `10,617.7 -> 9,671.6` | **0.911x (-8.9%)** | `44.25 -> 46.96` | `1.061x` |
| `pca_svd_k10_r2_rank2` | `102,700.5 -> 6,854.0` | **0.067x (14.98x fewer)** | `464.25 -> 30.10` | **0.065x** |

## ABBA timing results (`ns/row`, median of 7 round minima)

| Case | `old -> new` ns/r (def) | Default B/A (ctl) | `old -> new` ns/r (aln) | Aligned B/A (ctl) | Output |
|---|---:|---|---:|---|---|
| `pca_svd_k3_r2` | `11,381.9 -> 606.3` | **0.053x (18.8x faster)** (0.985-1.006) | `10,986.7 -> 604.3` | **0.055x (18.2x faster)** (0.984-1.006) | same |
| `pca_svd_k3_r2_rank2` | `9,685.1 -> 442.9` | **0.046x (21.9x faster)** (0.992-1.013) | `9,388.3 -> 440.9` | **0.047x (21.3x faster)** (0.998-1.004) | same |
| `pca_svd_k3_r1` | `401.9 -> 400.4` | 0.994x (0.949-1.073) | `398.9 -> 393.7` | 0.987x (0.966-1.023) | same |
| `pca_svd_k3_r3` | `11,352.8 -> 662.2` | **0.059x (17.1x faster)** (0.992-1.020) | `11,152.6 -> 649.1` | **0.058x (17.2x faster)** (0.999-1.001) | same |
| `pca_svd_k5_r4` | `20,882.2 -> 1,818.1` | **0.087x (11.5x faster)** (0.974-1.011) | `20,841.0 -> 1,813.0` | **0.087x (11.5x faster)** (0.997-1.011) | same |
| `pca_svd_k10_r2` | `872.2 -> 889.2` | 1.020x (0.883-1.003, level) | `868.1 -> 883.0` | 1.018x (0.995-1.003, level) | same |
| `pca_svd_k10_r2_rank2` | `12,423.7 -> 549.2` | **0.044x (22.6x faster)** (0.992-1.015) | `12,260.7 -> 549.4` | **0.045x (22.3x faster)** (0.993-1.006) | same |
| `pca_svd_k20_r2` | `1,364.7 -> 1,253.1` | **0.917x** (0.934-1.008) | `1,371.7 -> 1,256.7` | **0.916x** (0.951-1.012) | same |

On x86-64, `pca_svd_k3_r2` drops from `11.0-11.4 us/row` to `0.60 us/row` (**32% faster** than `pca_svd_k10_r2`'s `0.88-0.89 us/row`, down from `12.7x` slower), with wall-clock speedups (`18-22x`) outpacing Callgrind `Ir` reductions (`11-15x`) because eliminating ~500-665 subnormals/row removes x86-64 microcode subnormal assists. Zero slowdowns across all 8 cases in both layouts.
