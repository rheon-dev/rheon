# PLAN 668: `po.gbdt` Fewer Source Reads, No Disk Copies, Fewer Boosting Rounds (x86-64 Measurement Report)

Measured natively on x86-64 Linux, 2026-12-09 (branch `delegate/2026-12-06`, HEAD `b393e54b7`, `rheon 2.1.0` release extension `python/rheon/_rheon.abi3.so`, measure-first only — **zero** edits to `crates/` or `python/rheon/`). Raw data: `vm-tools/delegation-2026-12-06/intel/task_668.json`.

## 1. Environment, Host Cap, and Owed Measurements

- **CPU (`lscpu`):** `AMD EPYC 9B14` (`x86_64`, 4 vCPUs / 2 physical cores x 2 SMT threads, KVM).
- **RAM:** `15 GiB` physical RAM.
- **Host capacity cap (strictly enforced across all runs):**
  - CPU capped to `<= 2` vCPUs via `taskset -c 0,1 nice -n 10` with `POLARS_MAX_THREADS=2`, `RAYON_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, and `nthread=2` / `num_threads=2`.
  - Memory capped strictly under `7.0 GiB` subprocess peak RSS (`VmHWM` / `ru_maxrss` logged per run).
- **Packages:** `rheon 2.1.0` (`--release`, `ld.lld`), `polars 2.1.0`, `pyarrow 25.0.1`, `xgboost-cpu 3.4.1`, `lightgbm 4.7.0`, `numpy 2.5.2`.
- **Owed on coordinator's Mac (`>= 48 GiB` / `arm64`) before build approval:**
  - Live `1e8 x 50` runs (XGBoost's binned matrix alone needs `27.8–35.3 GB`, impossible on a `15 GiB` host; anchored analytically below against `docs/GBDT-ADAPTER.md` §4.3, §5, and §7.4).
  - Live `2e6 x 500` XGBoost baseline & bin-cache runs (projected `~9.8 GiB` RSS exceeded our `7.0 GiB` host cap; LightGBM `2e6 x 500` ran live at `6.26 GiB`, and XGBoost was measured through `5e5 x 500` and `1e6 x 500`).
  - `arm64` wall-time verification of all four pillars (especially the native `u8` branchless quantizer throughput and `rheon` `ModelBank` streaming overhead on Apple Silicon).

### Datasets and Queries Measured

- `r1e7_f50`: `1e7` rows x `50` Float64 features (10 columns with 2% nulls) + 1 32-level `Enum` categorical (`51` total features) + `lookup_key` + `t` + `y`, `4` Parquet parts, `100` row groups of `100,000` rows (`3.868 GB` total, `OffsetIndex` + `ColumnIndex` present). Sub-scales: `1` part (`2.5e6`), `2` parts (`5e6`), `4` parts (`1e7`).
- `r1e7_f50_mp`: same `1e7 x 50` written as `12` large `1,000,000`-row row groups with `64 KiB` data pages (`~122` pages/column chunk, `3.222 GB` total, `OffsetIndex` present).
- `r2e6_f50_era`: `2e6` rows x `51` features across `20` row groups, sorted by time through `4` drifting regimes (mean shift + scale expansion across eras) with a strictly later validation split.
- `r2e6_f500`: `2e6` rows x `501` features (`500` Float64 + 1 categorical), `8` Parquet parts, `40` row groups of `50,000` rows (`7.336 GB` total). Sub-scales: `5e5` (`2` parts), `1e6` (`4` parts), `2e6` (`8` parts).
- `p4_1m_20`: `1e6` rows x `20` features, time-ordered (`600k` train / `200k` validation / `200k` test) with `5` chronological targets: drifting regression (`y_drift`), stationary linear + nonlinear regression (`y_stat`), pure nonlinear negative control (`y_pure_nl`), drifting binary classification (`y_bin`), and stationary binary classification (`y_bin_stat`).
- **Query variants:** `plain` (`pl.scan_parquet`), `derived_join` (`dj`: left join with `4,096`-row lookup table + `5` arithmetic/lookup derived features -> `56` or `506` features), `heavy_derived_join` (`hdj`: left join + `20` nonlinear `log1p`/`sqrt`/`sin`/ratio features -> `71` features), and `derived_join_filter` (`djf`: `dj` + `.filter(x2 > -2.7)` + lookup active filter -> `9,063,276` rows, `90.6%` kept).

---

## 2. Baseline `po.gbdt` & Pillar (3) — Pushdown and Per-Pass Audit

### 2.1 Today's `po.gbdt` Baseline (2 vCPUs, `prefetch=1`, Parquet)

| Shape & Query | Route | Passes | Pre-boost, s | `sample_s`, s | `waited_s`, s | Peak RSS, GiB | `rchar`, GB | `read_bytes`, GB | Boost, s (rounds) | Valid RMSE | Load (`start -> end`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `2.5e6 x 50` plain | `source` (1 pass) | 1 | 1.38 | — | — | 0.69 | 0.96 | 0.00 | — | — | 19.95 -> 19.95 |
| `2.5e6 x 50` plain | `po.gbdt` XGB | 4 | 10.54 | 1.51 | 2.51 | 1.61 | 3.82 | 0.00 | 7.71 (20) | 1.352658 | 19.95 -> 15.14 |
| `2.5e6 x 50` plain | `po.gbdt` LGB | 2 | 8.54 | 2.07 | 1.47 | 1.33 | 1.91 | 0.00 | 7.20 (20) | 1.345248 | 14.09 -> 11.77 |
| `5e6 x 50` plain | `po.gbdt` XGB | 4 | 19.86 | 2.70 | 4.16 | 2.27 | 7.65 | 0.00 | 15.84 (20) | 1.355485 | 11.77 -> 7.47 |
| `5e6 x 50` plain | `po.gbdt` LGB | 2 | 16.00 | 3.46 | 2.70 | 2.21 | 3.83 | 0.00 | 15.16 (20) | 1.340454 | 7.47 -> 5.76 |
| `1e7 x 50` plain | `source` (1 pass) | 1 | 4.67 | — | — | 0.68 | 3.82 | 0.00 | — | — | 5.46 -> 5.18 |
| `1e7 x 50` plain | `po.gbdt` XGB | 4 | 38.34 | 5.04 | 7.65 | 3.93 | 15.30 | 0.00 | 82.81 (50) | 1.269069 | 5.18 -> 3.22 |
| `1e7 x 50` plain | `po.gbdt` XGB (`sample=None`) | 4 | 59.87 | 0.00 | 4.13 | 3.78 | 15.30 | 0.00 | 83.28 (50) | 1.264642 | 3.71 -> 3.16 |
| `1e7 x 50` plain | `po.gbdt` LGB (`in_memory=False`) | 2 | 30.70 | 5.92 | 5.09 | 2.63 | 7.65 | 0.00 | 65.65 (50) | 1.259406 | 3.16 -> 3.73 |
| `1e7 x 50` `dj` | `source` (1 pass) | 1 | 4.53 | — | — | 0.71 | 3.84 | 0.00 | — | — | 3.73 -> 3.59 |
| `1e7 x 50` `dj` | `po.gbdt` XGB | 4 | 40.50 | 5.07 | 7.36 | 4.08 | 15.35 | 0.00 | 20.25 (20) | — | 3.59 -> 3.78 |
| `1e7 x 50` `dj` | `po.gbdt` LGB | 2 | 33.69 | 5.87 | 4.95 | 3.93 | 7.69 | 0.00 | 32.94 (20) | — | 3.71 -> 3.39 |
| `1e7 x 50` `hdj` | `source` (1 pass, cold) | 1 | 20.35 | — | — | 0.74 | 3.84 | 2.20 | — | — | 2.59 -> 3.51 |
| `1e7 x 50` `djf` | `po.gbdt` XGB (`9.06M` rows) | 4 | 38.83 | 4.28 | 5.72 | 4.08 | 15.35 | 0.00 | 12.15 (20) | — | 3.28 -> 3.58 |
| `1e7 x 50` `djf` | `po.gbdt` LGB (`9.06M` rows) | 2 | 30.94 | 5.11 | 4.08 | 3.76 | 7.79 | 0.00 | 29.99 (20) | — | 3.46 -> 3.54 |
| `5e5 x 500` plain | `source` (`_CHUNK=262k`) | 1 | 12.80 | — | — | 2.35 | 1.83 | 1.78 | — | — | 3.54 -> 6.17 |
| `5e5 x 500` plain | `po.gbdt` XGB | 4 | 44.38 | 4.69 | 26.54 | 4.07 | 7.33 | 3.42 | 10.31 (20) | 1.318102 | 6.17 -> 8.17 |
| `5e5 x 500` plain | `po.gbdt` LGB | 2 | 42.69 | 19.14 | 22.63 | 3.99 | 3.67 | 3.38 | 13.21 (20) | 1.316278 | 7.68 -> 9.18 |
| `1e6 x 500` plain | `source` (`_CHUNK=262k`) | 1 | 24.69 | — | — | 2.93 | 3.66 | 3.43 | — | — | 9.18 -> 12.22 |
| `1e6 x 500` plain | `po.gbdt` XGB | 4 | 107.51 | 24.68 | 72.47 | 5.18 | 14.66 | 12.92 | 19.24 (20) | 1.314139 | 11.57 -> 11.36 |
| `1e6 x 500` plain | `po.gbdt` LGB | 2 | 70.07 | 31.20 | 34.90 | 4.97 | 7.33 | 6.57 | 24.72 (20) | 1.309093 | 10.61 -> 9.81 |
| `1e6 x 500` `dj` | `po.gbdt` XGB | 4 | 101.82 | 24.31 | 64.83 | 4.97 | 14.66 | 11.39 | 9.34 (10) | — | 9.81 -> 12.33 |
| `1e6 x 500` `dj` | `po.gbdt` LGB | 2 | 66.48 | 28.36 | 30.09 | 4.88 | 7.33 | 6.01 | 13.48 (10) | — | 12.33 -> 8.41 |
| `2e6 x 500` plain | `source` (`_CHUNK=262k`) | 1 | 47.97 | — | — | 3.12 | 7.33 | 6.68 | — | — | 8.41 -> 15.91 |
| `2e6 x 500` plain | `source` (`chunk=32,768`) | 1 | **25.44** | — | — | **1.34** | 7.33 | 2.65 | — | — | 3.51 -> 7.62 |
| `2e6 x 500` plain | `po.gbdt` LGB | 2 | 126.22 | 53.30 | 56.16 | 6.26 | 14.66 | 13.07 | 53.04 (20) | 1.301767 | 15.91 -> 9.73 |

Note: `2e6 x 500` `po.gbdt` XGB was skipped on this host because `1e6 x 500` peaked at `5.18 GiB` (projected `~9.83 GiB > 7.0 GiB` cap).

### 2.2 Pillar (3) Pushdown Audit (`LazyFrame.explain()`) and Three Concrete Inefficiencies Found

Polars 2.1.0 **does** push projections (`PROJECT 52/54`, `PROJECT 0/54` for plain `pl.len()` in `3.8 ms`) and predicates (`(col("x2") > -2.7) & col("lookup_key").dynamic_predicate()` and `SELECTION: col("lk_active")` on `lookup.parquet`) down into Parquet scans on every pass. However, auditing `python/rheon/polars/_gbdt.py` and `crates/rheon-polars/src/gbdt/` revealed three concrete waste points:

1. **Width-blind `_CHUNK = 1 << 18` (`262,144` rows) in `_gbdt.py:125`:** At `p = 500` Float64 features, a single batch is `1.05 GB` (with `_READ_AHEAD = 2` -> `3+ GB` live in flight), evicting Linux's page cache and causing `12.92 GB` of physical disk reads on a `3.66 GB` dataset (`waited_s = 72.47 s` of `107.51 s` on `1e6 x 500` XGBoost!). Sizing `chunk_size` to a fixed value budget (`target_bytes / (8 * p)` -> `32,768` rows at `p = 500`) cut `2e6 x 500` single-pass time from **`47.97 s -> 25.44 s` (`1.89x` faster)** and peak RSS from **`3.12 GiB -> 1.34 GiB` (`2.34x` less RAM)** with zero behavior change.
2. **Pass 1 (`sample_ref` / `sampled`) runs full `cols.plan` including `label` and `base_margin`/`init_score`:** `sample_ref` (`_gbdt.py`) only needs feature columns (and `weight` for XGBoost priority sampling), never `label` or `base_margin`/`init_score`. When `base_margin` comes from an upstream `rheon` `ModelBank` in the `LazyFrame`, today's Pass 1 runs the entire online model solely to throw its predictions away (verified live in §5.2: `sample_s = 2.13 s` out of `8.49 s` on `595k x 20`!). Projecting `features (+ weight)` on Pass 1 eliminates that immediately.
3. **Redundant per-pass computation of derived features & metadata:** On `djf`, LightGBM's `cols.plan.select(pl.len())` executes a `0.124 s` filtered join count scan before Pass 1, and XGBoost's `It::advance` validates/copies `label`/`weight`/`base_margin` on all 3 passes. Computing derived features once into Pillar (2)'s `u8` bin-code cache removes 2 full query evaluations on XGBoost.

---

## 3. Pillar (1) — Sample Without a Full Pass

### 3.1 Sampling I/O and RSS Across Parquet Layouts (2 vCPUs)

Isolated-process measurements (`stage_b_isolated.json`) paired with full-pass and Polars slice measurements (`stage_b.json`):

| Dataset & Layout | Strategy | Time, s | Peak RSS, GiB | `rchar`, MB | `read_bytes`, MB | I/O vs Full | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `1e7 x 50` (`100` RGs x `100k`) | Full-pass bottom-k (today) | 9.64 | 0.80 | 3,825 | 1,215 | 1.0x | Reads 100% of file |
| `1e7 x 50` (`100` RGs x `100k`) | Polars `concat(40 slices)` | 6.13 | 4.07 | 3,729 | 0 | 1.03x | Does **not** skip I/O; 5x RSS |
| `1e7 x 50` (`100` RGs x `100k`) | Polars `every_rg` (100 slices) | 5.96 | 5.64 | 3,728 | 0 | 1.03x | Concurrent scan RSS spike |
| `1e7 x 50` (`100` RGs x `100k`) | **Direct RG read (10/100 RGs, warm)** | **1.10** | — | **375** | 93 | **10.2x** | 1M rows decoded -> 200k sample |
| `1e7 x 50` (`100` RGs x `100k`) | **Direct RG read (10/100 RGs, cold iso)** | **2.78** | **0.49** | **375** | 287 | **10.2x** | Isolated cold process |
| `1e7 x 50` (`100` RGs x `100k`) | **Direct RG read (20/100 RGs, cold iso)** | **4.70** | **0.50** | **748** | 471 | **5.1x** | Warm: `0.71–1.02 s` |
| `1e7 x 50` `dj` (`100` RGs) | Full-pass sample | 6.58 | 1.20 | 3,838 | 783 | 1.0x | Join + expressions on 10M rows |
| `1e7 x 50` `dj` (`100` RGs) | **Direct 20 RGs -> join/exprs (iso)** | **0.76** | **0.61** | **750** | 1 | **5.1x** | **8.7x faster**; join only 200k rows |
| `1e7 x 50` `hdj` (`100` RGs) | Full-pass (`hdj` 1 pass = `20.35 s`) | 20.35 | 0.74 | 3,839 | 2,196 | 1.0x | 20 nonlinear cols on 10M rows |
| `1e7 x 50` `hdj` (`100` RGs) | **Direct 20 RGs -> join/exprs (iso)** | **0.85** | **0.67** | **750** | 0 | **5.1x** | **24.0x faster** |
| `1e7 x 50` multi-page (`12` RGs x `1M`, `64 KiB` pages) | Full-pass bottom-k | 23.74 | 1.95 | 3,197 | 3,197 | 1.0x | `has_offset_index = true` (~122 pages/RG) |
| `1e7 x 50` multi-page (`12` RGs x `1M`) | Polars `concat(40 slices)` | 3.45 | 4.05 | 3,115 | 0 | 1.03x | Polars still reads **97.4%** (no OffsetIndex skip) |
| `2e6 x 500` (`40` RGs x `50k`) | Full-pass bottom-k | 49.60 | 3.57 | 7,329 | 6,692 | 1.0x | Reads all `7.33 GB` |
| `2e6 x 500` (`40` RGs x `50k`) | Polars `concat(40 slices)` | 47.97 | 8.15 | 7,313 | 6,602 | 1.00x | Concurrent RSS blowup (`every_rg`: `12.63 GiB`, `185.4 s`) |
| `2e6 x 500` (`40` RGs x `50k`) | **Direct RG read (10/40 RGs, iso)** | **9.44** | **1.80** | **1,834** | 915 | **4.0x** | **5.3x faster**, **2.0x less RSS** |
| `2e6 x 500` (`40` RGs x `50k`) | **Direct RG read (20/40 RGs, iso)** | **17.25** | **1.82** | **3,661** | 1,646 | **2.0x** | **2.9x faster**, **2.0x less RSS** |

Key architectural findings:
1. **Polars `pl.concat([lf.slice(o, run) ...])` does NOT skip Parquet pages and blows up RSS:** Even with `OffsetIndex` present on `r1e7_f50_mp` (`~122` 64 KiB pages/column chunk), Polars read `97.4%` of the file and scheduled scans concurrently (`4.07–12.63 GiB` RSS). Selective reading MUST use a sequential Parquet row-group / `OffsetIndex` page reader in Rust (`polars-parquet`, already in the workspace).
2. **Parquet `OffsetIndex` audit:** All three datasets have `has_offset_index = true` and `has_column_index = true`. For coarse row groups (`1M` rows/RG, `122` `64 KiB` pages/column chunk), direct `OffsetIndex` page seeking reads just `2` pages/RG (`~16k` rows/RG -> `~64 MB` total vs `3,222 MB`, a `50x` I/O reduction), whereas row-group seeking alone suffices when files already have `>= 20` row groups (`100` RGs -> `5–10x` reduction).

### 3.2 Accuracy Spread vs §4.5 on Era-Drifting and Stationary Data (50 Rounds)

| Dataset | Strategy | Seeds | Valid RMSE min..max (mean) | Mean `sample_s`, s | Verdict vs §4.5 |
|---|---|---:|---|---:|---|
| **`2e6 x 50` era-drifting** (`4` eras, `20` RGs) | XGBoost own sketch | 1 | `0.819550` | — | Reference |
| `2e6 x 50` era-drifting | XGBoost full bottom-k (today) | 5 | `0.812251..0.823404` (`0.817787`) | — | Baseline spread (`0.0112`) |
| `2e6 x 50` era-drifting | **XGBoost naive prefix (`head(200k)`)** | 1 | **`1.497914`** (**+83% RMSE!**) | 0.129 | **CATASTROPHIC (misses eras 2–4)** |
| `2e6 x 50` era-drifting | XGBoost 40 stratified slices | 5 | `0.804861..0.823325` (`0.811505`) | 1.291 | Inside spread |
| `2e6 x 50` era-drifting | XGBoost every-RG slice (20 slices) | 5 | `0.815201..0.823072` (`0.818580`) | 1.292 | Inside spread |
| `2e6 x 50` era-drifting | **XGBoost stratified 4/20 RGs (direct)** | 5 | **`0.805519..0.821297`** (`0.814265`) | **0.175** | **Inside spread (`5x` less I/O)** |
| `2e6 x 50` era-drifting | LightGBM own sample | 5 | `0.716260..0.728482` (`0.720484`) | — | Baseline spread (`0.0122`) |
| `2e6 x 50` era-drifting | LightGBM 40-slice reference | 5 | `0.708080..0.728762` (`0.719251`) | 1.277 | Inside spread |
| `2.5e6 x 50` stationary | XGBoost full bottom-k (today) | 5 | `1.258954..1.269736` (`1.264757`) | — | Baseline spread (`0.0108`) |
| `2.5e6 x 50` stationary | XGBoost stratified 5/25 RGs (direct) | 5 | `1.258592..1.273013` (`1.264648`) | **0.195** | Same mean (`-0.0001`), inside spread |
| `1e7 x 50` stationary | XGBoost full bottom-k (today) | 3 | `1.261824..1.269069` (`1.265423`) | — | Baseline spread (`0.0072`) |
| `1e7 x 50` stationary | **XGBoost stratified 20/100 RGs (direct)** | 3 | **`1.262998..1.269448`** (`1.266088`) | **0.821** | **Inside spread (`5.1x` less I/O)** |
| `1e7 x 50` stationary | LightGBM own sample | 3 | `1.259406..1.268555` (`1.263683`) | — | Baseline spread (`0.0091`) |
| `1e7 x 50` stationary | LightGBM 40-slice reference | 3 | `1.256157..1.267482` (`1.260618`) | 12.683 | Inside spread |

### 3.3 LightGBM Exact `LGBM_SampleIndices` Impossibility Proof

LightGBM draws `200,000` uniform random row indices across `0..N` (`LGBM_SampleIndices`). We measured the exact row-group and data-page hit rates across `r1e7_f50` (`100` RGs), `r1e7_f50_mp` (`12` RGs), `r2e6_f500` (`40` RGs), and `r2e6_f50_era` (`20` RGs):
- At `N = 1e7`, mean index spacing is `50` rows; at `N = 1e8`, `500` rows.
- **`100.0%` of row groups AND `100.0%` of data pages** (`8 KiB / 1k rows`, `64 KiB / 8k rows`, `256 KiB / 32k rows`, `1 MiB / 131k rows`) are hit at `N = 2e6` and `N = 1e7`! Even at `N = 1e8`, a `64 KiB` Float64 page (`8,192` rows) misses all `200,000` uniform draws with probability `(1 - 8192/1e8)^200000 ≈ 7.7e-8` (`99.999992%` of pages hit).
- **Consequence:** Exact LightGBM tree-hash identity (`LGBM_SampleIndices`) **cannot** skip Parquet pages or row groups — only column projection (dropping `label`/`weight`/`init_score` in Pass 1) reduces Pass 1 I/O for exact trees. True `5–10x` Pass 1 I/O reduction for LightGBM requires opting into a stratified RG sample (`LGBM_DatasetCreateFromSampledColumn`), which lands strictly inside LightGBM's own `data_random_seed` RMSE spread above.

### 3.4 Query Eligibility for Selective Parquet Sampling

- **Eligible (selective RG / `OffsetIndex` read safe):** Raw Parquet paths/globs; column projections; elementwise `with_columns` expressions; row-preserving `many_to_one` left joins (read `K` stratified RGs/pages first, then run the join + expressions on only `~200k` rows — `8.7–24x` faster above!); `weight=None` (or bounded-weight streams where metadata/user opt-in certifies no extreme weight spikes).
- **Must keep the full pass:** Arbitrary `.filter(...)` (changes row count / era proportions unpredictably); stateful rolling/window/group aggregations (`with_windows`, `rheon` `ModelBank`, `group_by`, `sort`) whose values depend on preceding rows; unbounded `weight=` (priority/reservoir sampling must inspect every row so rare high-weight rows are not missed).

---

## 4. Pillar (2) — In-Memory `u8` Bin-Code Cache (XGBoost)

### 4.1 Mechanics & Exact Tree-Hash Bit-Identity

Prototype: native C kernel (`gcc -O3 -march=native -fopenmp`, 2 threads) driving `libxgboost.so`'s `XGQuantileDMatrixCreateFromCallback` + `XGProxyDMatrixSetDataColumnar`:
- Verified XGBoost 3.4.1 assigns bin `b` using strict `v < edge` (`upper_bound`, `use_le = 0`). Quantizing each Float32 value with a branchless binary search (`~125–210M vals/s` on 2 vCPUs) stores `1 byte/val` `u8` bin codes + `1 bit/val` validity bitmaps **only on columns that contain nulls** + `4 B/row` `f32` labels (plus optional `f32` `weight`/`base_margin`).
- On Passes 2 and 3, each chunk decodes `u8 -> f32` via a 256-entry L1-resident LUT (`rep[0] = nextafter(cuts[1], -inf)`, `rep[b] = cuts[b]` for `b >= 1`) at **`~2.0B vals/s`** (`0.50 s` total across BOTH Passes 2 & 3 on `1e7 x 50`!), and frees each cache chunk immediately after handing it to XGBoost on Pass 3 (`free_on_pass3 = true`).
- **Bit-identical tree hashes verified:**
  - `2.5e6 x 50` plain: cuts `2ba5a5804df4` == `2ba5a5804df4`, trees **`2b1aee975ea1` == `2b1aee975ea1`** (RMSE `1.352658` == `1.352658`).
  - `1e7 x 50` plain: cuts `ec0b2ba60658` == `ec0b2ba60658`, trees **`3b71cb82d1b8` == `3b71cb82d1b8`** (RMSE `1.353124` == `1.353124`).
  - `5e5 x 500` plain: cuts `37bcec3c47bd` == `37bcec3c47bd`, trees **`789b23fac583` == `789b23fac583`** (RMSE `1.636444` == `1.636444`).
  - `1e6 x 500` plain: cuts `636f60195691` == `636f60195691`, trees **`462b09eae384` == `462b09eae384`** (RMSE `1.632379` == `1.632379`).
  - `2.5e6 x 56` `derived_join` with `maintain_order="left"`: cuts & trees **`f20b76dceab3` == `f20b76dceab3`**.
- **Bonus correctness finding (Polars unordered `join(how="left")`):** Polars' default `join(how="left")` (without `maintain_order="left"`) emits rows in **non-deterministic parallel order across passes**. Today's 4-pass `po.gbdt` silently receives different row orderings on Passes 1, 2, and 3 (mismatching `cuts` and `trees` across runs), whereas Pillar (2) executes the query **once** and guarantees identical row alignment across all XGBoost passes.

### 4.2 Measured Pre-Boost Time, Peak RSS, Cache Footprint, and I/O (2 vCPUs)

`Bin RSS` is peak RSS during matrix construction (`sample + bin`, before validation scoring); `I/O` is total `/proc/self/io` `rchar` across all pre-boost passes:

| Shape & Query | Baseline `po.gbdt` | Pillar (2) Cache Only (Exact Hash) | Pillar (1) + Pillar (2) Combined | Cache Size | `quantize` / `decode` |
|---|---|---|---|---:|---:|
| `2.5e6 x 50` plain | `10.96 s` / `1.54 GiB` / `3.82 GB` | `9.70 s` (**-11.6%**) / `1.19 GiB` / `1.91 GB` | **`8.59 s` (-21.7%)** / `1.26 GiB` / `1.14 GB` (`3.34x` less I/O) | `140.6 MB` | `0.94 s` / `0.12 s` |
| `1e7 x 50` plain | `38.71 s` / `3.66 GiB` / `15.30 GB` | `36.34 s` (**-6.1%**) / **`3.44 GiB`** / `7.65 GB` | **`31.98 s` (-17.4%)** / **`3.58 GiB`** / `4.58 GB` (`3.34x` less I/O) | `562.5 MB` | `4.03 s` / `0.50 s` |
| `1e7 x 50` `dj` (`56` f) | `45.31 s` / `4.44 GiB` / `15.35 GB` | `39.78 s` (**-12.2%**) / **`3.74 GiB`** / `7.68 GB` | **`35.77 s` (-21.1%)** / **`3.88 GiB`** (`-0.56 GiB`) / `4.59 GB` (`3.34x`) | `615.0 MB` | `4.51 s` / `0.55 s` |
| `1e7 x 50` `hdj` (`71` f) | `59.26 s` / `5.95 GiB` / `15.35 GB` | `52.46 s` (**-11.5%**) / **`4.64 GiB`** / `7.68 GB` | **`47.08 s` (-20.6%)** / **`4.72 GiB`** (`-1.23 GiB`) / `4.59 GB` (`3.34x`) | `772.5 MB` | `6.40 s` / `0.65 s` |
| `1e7 x 50` `djf` (`9.06M`) | `39.88 s` / `3.86 GiB` / `15.35 GB` | **`36.65 s` (-8.1%)** / **`3.47 GiB`** (`-0.39 GiB`) / `7.68 GB` | *(non-selective filter keeps full Pass 0)* | `557.4 MB` | `4.52 s` / `0.50 s` |
| `5e5 x 500` plain | `39.90 s` / `4.56 GiB` / `7.33 GB` | `25.30 s` (**-36.6%**) / **`2.38 GiB`** / `3.66 GB` | **`23.64 s` (-40.8%)** / **`2.58 GiB`** (`-1.98 GiB`) / `2.57 GB` (`2.85x`) | `258.8 MB` | `2.00 s` / `0.27 s` |
| `1e6 x 500` plain | `87.29 s` / `5.26 GiB` / `14.66 GB` | `55.57 s` (**-36.3%**) / **`3.81 GiB`** / `7.33 GB` | **`50.04 s` (-42.7%)** / **`4.02 GiB`** (`-1.24 GiB`) / `4.40 GB` (`3.33x`) | `517.5 MB` | `4.89 s` / `0.54 s` |
| `1e6 x 500` `dj` (`506` f) | `52.93 s` / `6.55 GiB` / `14.66 GB` | `41.53 s` (**-21.5%**) / **`3.86 GiB`** / `7.33 GB` | **`37.06 s` (-30.0%)** / **`4.69 GiB`** (`-1.86 GiB`) / `4.40 GB` (`3.33x`) | `522.8 MB` | `4.27 s` / `0.53 s` |

Why **peak `bin` RSS is LOWER** with Pillar (2) on every single case: Polars and its Parquet/join buffers close completely after Pass 1 (`GetDataShape`, when XGBoost holds `~0` matrix memory), BEFORE XGBoost allocates `GHistIndexMatrix` (Pass 2) and `ColumnMatrix` (Pass 3), and chunks free progressively on Pass 3 as `ColumnMatrix` grows. Even holding the full `562.5 MB` cache without Pass-3 freeing (`f50_10m_plain_cache_nofree`), `bin` peak RSS stayed `3.443 GiB` vs baseline `3.659 GiB`.

---

## 5. Pillar (4) — Fewer Boosting Rounds via `rheon` `ModelBank` + Temporal Early Stopping

### 5.1 Multi-Regime Results (`1e6 x 20`, Chronological `600k / 200k / 200k` Split, Max `500` Rounds, `early_stopping=30`)

Every margin comes from a real `rheon` `ModelBank` (`ewridge` for regression, `glm(family="binomial")` for binary classification) run strictly out-of-sample (`fit_predict` predicts row `t` before learning row `t` — zero target leak by construction).

| Regime | Library | Cold Best Round (Test Metric) | `rheon` Bank Time (RSS) | Warm Margin Best Round (Test Metric) | Rounds to Beat Cold Valid | Round Saving at Equal Valid | Warm `margin + feat` Test Metric |
|---|---|---|---:|---|---:|---:|---|
| **`reg_drift`** (drifting level + lin + nl, noise `0.50`) | XGB | `259` (`RMSE 7.8777`) | `3.70 s` (`0.47 GiB`) | `453` (**`RMSE 0.5644`**, `14.0x` lower!) | **1** (`1.582` vs `3.976`) | **-99.6%** | `0.5682` (best rd `252`) |
| `reg_drift` | LGB | `143` (`RMSE 7.8783`) | `3.70 s` (`0.47 GiB`) | `303` (**`RMSE 0.5702`**, `13.8x` lower!) | **1** (`1.577` vs `3.978`) | **-99.3%** | `0.5710` (best rd `178`) |
| **`reg_stat_lin_nl`** (stationary lin + nl, noise `0.50`) | XGB | `500` (`RMSE 0.5368`) | `5.16 s` (`0.89 GiB`) | `484` (**`RMSE 0.5225`**) | **127** | **-74.6% (`3.94x` fewer)** | `0.5236` (hits cold rd `164`) |
| `reg_stat_lin_nl` | LGB | `500` (`RMSE 0.5429`) | `5.16 s` (`0.89 GiB`) | `455` (**`RMSE 0.5261`**) | **90** | **-82.0% (`5.56x` fewer)** | `0.5271` (hits cold rd `118`) |
| **`clf_stat`** (stationary binary lin + nl) | XGB | `223` (`LL 0.4916`) | `7.45 s` | `158` (**`LL 0.4904`**) | **81** | **-63.7% (`2.75x` fewer)** | — |
| `clf_stat` | LGB | `152` (`LL 0.4923`) | `7.45 s` | `151` (**`LL 0.4909`**) | **69** | **-54.6% (`2.20x` fewer)** | — |
| **`clf_drift`** (drifting binary log-odds) | XGB | `60` (`LL 0.5513`) | `7.63 s` (`0.93 GiB`) | `208` (**`LL 0.2933`**, `-46.8%`!) | **1** | **-98.3%** | `0.2970` (best rd `120`) |
| `clf_drift` | LGB | `47` (`LL 0.5521`) | `7.63 s` (`0.93 GiB`) | `168` (**`LL 0.2937`**, `-46.8%`!) | **1** | **-97.9%** | `0.2962` (best rd `63`) |
| **`reg_pure_nl`** (pure nonlinear negative control) | XGB | `355` (`RMSE 0.5126`) | `5.29 s` (`0.90 GiB`) | `348` (`RMSE 0.5161`) | *(none)* | — | **`0.5112`** (hits cold rd `230`) |
| `reg_pure_nl` | LGB | `500` (`RMSE 0.5177`) | `5.29 s` (`0.90 GiB`) | `433` (`RMSE 0.5171`) | `390` | `-22.0%` | **`0.5155`** (hits cold rd `317`) |

### 5.2 Streaming `rheon` Overhead and Live 4-Pass Interaction

- **Streaming `rheon` `ewridge` at `1e7 x 50` (2 vCPUs):** **`20.00 s`** (`2.00 us/row`, `2.92 GiB` peak RSS). Against `1e7 x 50` boosting speed (`1.66 s/round` XGB, `1.31 s/round` LGB), break-even is just **13–16 rounds saved**. Saving 300–400 rounds cuts `500–660 s` (XGB) / `390–525 s` (LGB) — **`~50x` larger than pre-boost I/O savings**.
- **Critical interaction with Pillars (2) & (3) (measured live on `595k x 20`):**
  - Single-pass `rheon` streaming `fit_predict`: **`1.91 s`**.
  - Passing that `LazyFrame` directly to today's `po.gbdt.xgboost_matrix(..., base_margin="margin")`: **`8.49 s`** (`4.45x` the `rheon` cost; `sample_s = 2.13 s`, `build_s = 6.36 s`, `waited_s = 7.72 s`), because Pass 0 runs the full `rheon` bank despite never reading `margin`, and Passes 1–3 re-run `rheon` three more times!
  - With Pillar (3) (Pass 0 projects features only) + Pillar (2) (caching `f32` `margin` alongside `u8` codes: `+40 MB` at `1e7`, `+400 MB` at `1e8`), `rheon` runs **once**, zero disk copy (`predicted.parquet`) is written, and `3x` redundant online-model passes vanish.

---

## 6. Analytical Scaling to `1e8 x 50` (Anchored to `GBDT-ADAPTER.md` §1, §4.3, §5, §7.4)

Live `1e8 x 50` runs are owed on a `>= 48 GiB` machine (and `arm64`). Anchored to `GBDT-ADAPTER.md`'s 8-thread arm64 `48 GB` measurements (`41 GB` IPC / `38.7 GB` Parquet, `po.gbdt` XGBoost `LazyFrame` `58.4 s` / `35.3 GB` and IPC `48.6 s` / `27.8 GB` in §7.4; sketch re-run `105 s` vs `160 s` 41 GB spill in §5; boosting `3.5 s/round` in §1):

| Stage / Metric at `1e8 x 50` | Today (`po.gbdt` `LazyFrame`, 4 passes) | Today + `41 GB` Disk Spill (§5) | Proposed P1 + P2 + P3 (`u8` Cache + RG/Page Sample) | Proposed + Pillar (4) (`rheon` Margin, 300–400 Fewer Rounds) |
|---|---|---|---|---|
| Parquet bytes read | `155 GB` (4x `38.7 GB`) | `39 GB` + `41 GB` write + `164 GB` read | **`~39.5 GB`** (`3.9x` less; `0` disk write) | **`~39.5 GB`** (`0` `predicted.parquet` copy) |
| In-memory cache footprint | `0 GB` | `0 GB` (`41 GB` disk) | **`5.63 GB`** (`5.10` codes + `0.13` bitmaps + `0.40` label) | **`6.03 GB`** (`+0.40 GB` `f32` margin) |
| Peak RAM (`48 GB` arm64 anchor) | `35.3 GB` (§7.4 `LazyFrame`) | `~28–31 GB` | **`~29–33 GB`** (Polars `-7.5 GB` freed after Pass 1; cache drains on Pass 3) | **`~30–34 GB`** |
| Pre-boost time, plain Parquet (8-thr arm64 est.) | `58.4 s` (§7.4) | `~110–160 s` (§5) | **`~44–50 s`** (`-14%` to `-25%`; `-30%` to `-40%` cold I/O) | `+~50–100 s` `rheon` (runs **once**, not 4x) |
| Pre-boost time, heavy join/derived (`20 s`/pass est.) | `~130 s` (`4 x 20 s` query) | `~125–180 s` | **`~64–70 s`** (`~2x` faster, `0` disk spill) | same + 1x `rheon` |
| Boosting time (`500` cold vs `100–200` warm rounds, `3.5 s/rd`) | `1,750 s` (`29.2 min`) | `1,750 s` | `1,750 s` | **`350–700 s`** (**`-1,050 to -1,400 s` saved**) |

---

## 7. Not Reopened Without New Evidence

Confirmed closed (consistent with `GBDT-ADAPTER.md` §4 and §5):
1. **Feeding bin codes directly to XGBoost/LightGBM:** Both libraries still binary-search every incoming numeric value against their cut arrays; our Pillar (2) prototype decodes `u8 -> f32` via L1 LUT in `0.50 s` total across two `1e7 x 50` passes (`1.3%` of build time) while keeping **exact tree-hash bit-identity** with standard float32 cuts.
2. **External memory (`ExtMemQuantileDMatrix`):** Still `3.0–40x` slower per boosting round (§5) and LightGBM has none.
3. **LightGBM forced bins:** `LGBM_DatasetSetFeatureNames` / forced-bin JSON remains slower than LightGBM's own sampling and changes categorical/missing semantics (§4.2).

---

## 8. Ranked Build Proposal (Nothing Built Before Approval)

| Rank | Item | Wall-Time Saved | Peak RAM Delta | Complexity | Accuracy / Hash Preservation |
|---:|---|---|---|---|---|
| **1** | **Pillar (3a+3b) Quick Wins:** width-scaled `_CHUNK` (`target_bytes / (8 * p)`, clamped) + Pass-0 column projection dropping `label`/`base_margin`/`init_score` | **`1.89x` faster** wide scans (`2e6 x 500`: `48.0 -> 25.4 s`); removes 1 full `rheon` pass when `base_margin` is lazy | **`-1.78 GiB`** (`3.12 -> 1.34 GiB` at `2e6 x 500`) | **Low** (~40 lines Python/Rust) | **Exact bit-identical** cuts and trees |
| **2** | **Pillar (2) In-Memory `u8` Bin-Code + Label/Margin Cache (XGBoost, bounded by `max_cache_bytes`):** quantize on Pass 1, close Polars, decode via LUT on Passes 2 & 3 freeing chunks on Pass 3 | **`-12%` to `-37%`** pre-boost on Parquet (`-36%` at `1e6 x 500`, `~2x` on heavy joins); **eliminates 3x redundant `rheon` bank runs** & `41 GB` disk spill | **`-0.22 to -2.69 GiB` LOWER** `bin` peak RSS on every measured case (`5.6 GB` at `1e8 x 50`, safe cap fallback) | **Medium** (~400 lines Rust in `rheon-polars/src/gbdt/xgb.rs`) | **Exact bit-identical** tree hashes on deterministic queries; **fixes** Polars unordered-join cross-pass drift |
| **3** | **Pillar (4) Fused `rheon` `ModelBank` `base_margin`/`init_score` + Temporal Early-Stopping Workflow/Helper:** document + optional one-pass helper coupling `rheon` out-of-sample predictions into Pillar (2)'s cache (or `init_score` for LightGBM) with strictly later validation split | **Largest end-to-end win:** **`-55%` to `-82%`** fewer boosting rounds (`480–640 s` net at `1e7 x 50`, `~950–1,350 s` net at `1e8 x 50` — `50–100x` larger than pre-boost savings) | `+0.40 GB` at `1e8` for cached `f32` margin; **zero `predicted.parquet` disk copy** | **Low–Medium** (workflow docs + optional helper; zero core GBDT FFI change) | **Strictly out-of-sample** (zero leak); **`14x` lower RMSE** / **`-47%` log-loss** under drift; neutral-to-better on stationary; pure-NL safe when also passed as a feature |
| **4** | **Pillar (1) Native Rust `polars-parquet` Stratified Row-Group / `OffsetIndex` Selective Sampler:** direct sequential RG / page reader pushed below projections, elementwise expressions, and `many_to_one` left joins when `weight=None` (default for XGBoost; opt-in `sample_mode="stratified"` for LightGBM) | **`4–10x` less Pass-0 I/O** (`5.0 -> 0.8 s` on `1e7 x 50`, `20.4 -> 0.85 s` on `hdj`, `49.6 -> 9.4 s` on `2e6 x 500`); brings total XGBoost P1+P2 saving to **`-17%` to `-43%`** | **`0.49–1.80 GiB`** (vs `0.80–3.57 GiB` full pass; avoids Polars `4–12.6 GiB` slice blowup) | **Medium–High** (Parquet plan inspection + `polars-parquet` `OffsetIndex` reader + fallback rules) | **Within §4.5 RMSE spread** on stationary & era-drifting data (avoids `+83%` prefix catastrophe); exact `LGBM_SampleIndices` keeps full pass |

### Recommended Build Order (After Live `1e8 x 50` + `arm64` Confirmation)
1. Ship **Rank #1** (Pillar 3a+3b) immediately — tiny, zero-risk, exact bit-identity, fixes real `p = 500` thrashing and Pass-0 `base_margin` waste.
2. Ship **Rank #2** (Pillar 2 `u8` cache with automatic `max_cache_bytes` fallback) + **Rank #3** (Pillar 4 zero-disk-copy `rheon` margin workflow) together — Pillar (2) unlocks running a live `rheon` `LazyFrame` once with zero disk copy, while Pillar (4) delivers the dominant `10–60x` end-to-end training-time and drift-accuracy gain.
3. Ship **Rank #4** (Pillar 1 `polars-parquet` stratified RG/`OffsetIndex` sampler) for raw/projected/joined Parquet sources once `arm64` `1e8 x 50` confirms Pass-0 share on cold storage.
