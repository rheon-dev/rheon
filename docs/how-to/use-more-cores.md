<!-- kind: how-to -->
# Use more cores

Scale a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) across multiple CPU cores by giving it parallel work units, configuring `threads=`, and splitting wide specs across idle threads.

A model bank dispatches independent work per [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) and [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) onto its thread pool, so throughput grows with the number of independent pieces. Changing thread count never alters numerical outputs ([Where the time goes](../explanation/where-the-time-and-memory-go.md#where-the-time-goes)).

## Prerequisites

Prepare rheon on a multi-core machine:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The examples read `ticks.parquet` (400 rows across four stocks in `stock_id`); the first example writes its own synthetic file.
- A machine with more than one CPU core.

## Give the bank more pieces of work

**Expose parallelism by combining groups, specs, half-life grids, or wide-spec splits inside one bank.**

1. **Group models with `group=`** (such as `group="stock_id"`). Every group runs as an independent parallel unit.
2. **Fit all specs in one bank or `.rheon.fit_predict(specs)` call** instead of looping over separate banks. Every spec runs in parallel and the input file is read once.
3. **Pass multiple half-lives as a list** (`half_life=[100.0, 1000.0]`) rather than duplicating specs.
4. **Enable intra-spec splitting for a single wide spec** ([Split one wide spec across threads](#split-one-wide-spec-across-threads)).

| parallelism lever | how the bank parallelizes it | measured speedup |
|---|---|---|
| `group=` on a spec | one work unit per group | 20 features across 64 groups: 7.3× from 1 to 14 threads on a 14-core machine |
| multiple specs in one bank | one work unit per spec | 8 single-group specs (20 features, 300,000 rows): 155 ms in one bank vs. 641 ms sequentially |
| list `half_life=` grid | each half-life keeps separate running sums that run in parallel (ridge and feature-set grids share one set of sums and expand at solve time) | |
| `shards` on wide `marginal` | splits feature pairs across bank threads within a group ([`marginal`](../models/covariance-and-moments.md#marginal--every-pairs-moments-kept-in-the-state)) | |
| `gram_threads` on wide `ewridge` or `ew_cov` | splits per-row `k × k` [Gram](../GLOSSARY.md#fitting-a-model) work or block merges across bank threads from 725 columns (or above 256 with `gram_block_rows`); `"auto"` (default) splits only when active groups leave half the threads idle | 1 group at 2,000 features: 3.0× with `"auto"` on 14 threads; 4 groups at 800 features: 1.6×; 28 groups: neutral (taking all threads was 9–11% slower; see [`gram_threads`](../GRAM.md#one-wide-gram-on-several-threads)) |
| Python prefetch thread | `ModelBank.fit_predict` releases the GIL while fitting, letting a Python thread read ahead | |

**Running multiple specs together produces bit-for-bit identical results to fitting each alone.** This script generates a 300,000-row Parquet file with 20 features and compares eight `ewridge` specs run together versus one by one. Wall times include Parquet I/O and vary by hardware, while outputs match to the bit:

```python
import time

import numpy as np
import polars as pl
from rheon import polars as rp

# Generate 300,000 rows of 20 features and eight specs with different half-lives.
rng = np.random.default_rng(2)
n = 300_000
features = [f"x{j}" for j in range(20)]
pl.DataFrame(
    {"y": rng.standard_normal(n)} | {f: rng.standard_normal(n) for f in features}
).write_parquet("specs.parquet")
specs = [rp.spec.ewridge(f"h{h}", targets=["y"], features=features, half_life=float(h))
         for h in (100, 200, 400, 800, 1600, 3200, 6400, 12800)]   # eight parallel specs

# Time all eight specs in one bank versus running each spec separately.
start = time.perf_counter()
together = pl.scan_parquet("specs.parquet").rheon.fit_predict(specs).collect()
in_one_bank = time.perf_counter() - start

start = time.perf_counter()
alone = [pl.scan_parquet("specs.parquet").rheon.fit_predict([s]).collect() for s in specs]
one_at_a_time = time.perf_counter() - start

# Print wall times and verify bit-for-bit equality across every spec.
print(f"time: {in_one_bank:.2f} s in one bank, {one_at_a_time:.2f} s one at a time")
same = all(together[s["name"]].equals(a[s["name"]]) for s, a in zip(specs, alone))
print("the same output either way:", same)
```

```text
time: 0.42 s in one bank, 1.56 s one at a time
the same output either way: True
```

## Set the bank's thread count

**Control bank parallelism with `threads=` on the bank or query call.** `ModelBank(specs, threads=8)`, `ModelBank.load(path, threads=8)`, `rp.fit_predict(..., threads=8)`, `rp.predict`, `lf.rheon.fit_predict`, `lf.rheon.predict`, `rheon.gram`'s `lars_path` / `lars_paths` / `solve_subsets`, and the command line (`--threads 8` or `threads` in TOML) all accept it.

1. **Pass an explicit integer `threads=n`** to use a pool of `n` threads. Banks requesting the same count share one pool (freed when the last bank drops), and matching the default pool size reuses the shared default pool.
2. **Leave `threads=None` (default)** to use the process-wide shared pool: one thread per core unless `RHEON_MAX_THREADS` overrides it.

On a machine with many cores, cap the threads where memory is committed when it is reserved. Each thread that runs a large matrix product keeps a packing buffer of twice the processor's last-level cache (its L3) for as long as the thread lives. That is `threads x 2 x L3` in all: with a 260 MiB L3 it is 520 MiB a thread, 33 GiB at 64 threads. Linux and macOS back only the pages a product touches, so resident memory is unaffected. Windows commits the buffer whole, as does Linux under strict overcommit (`vm.overcommit_memory = 2`) or an address-space limit. There, set `RHEON_MAX_THREADS` or pass `threads=n` so that `n x 2 x L3` fits the memory you can commit, and note that each distinct `threads=` count alive at once is another pool with its own buffers.

Thread count is not saved in state files, and neither outputs nor saved state bytes depend on it. Values below `1`, above `1024` (or the host core count if larger), floats, and bools are refused (`None` — not `0` — requests the default pool).

**Two environment variables configure the default pools independently:**

| variable | controls | unset or `0` | when read | inspect with |
|---|---|---|---|---|
| `RHEON_MAX_THREADS` | default bank thread pool (when `threads=None`) | one thread per core | first chunk fit or predicted with `threads=None`, or first `rheon.thread_pool_size()` | [`rheon.thread_pool_size()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.thread_pool_size) |
| `POLARS_MAX_THREADS` | Polars readers, writers, and Parquet read-ahead ([Bound a run's memory](bound-memory.md#give-polars-fewer-threads-and-the-bank-every-core)) | one thread per core | `import polars` (triggered by `import rheon`) | `pl.thread_pool_size()` |

Because Polars has no per-call thread parameter, set `POLARS_MAX_THREADS` before importing Polars — either in the shell (`POLARS_MAX_THREADS=8 python fit.py`) or via `os.environ` at script startup. `RHEON_MAX_THREADS` is read once on first default-pool use and ignored afterward; explicit `threads=` ignores it. An invalid or out-of-range `RHEON_MAX_THREADS` raises `ValueError` on first default-pool use. Giving both pools all cores causes no contention: models execute strictly on bank threads, while Polars computes formula-target expressions once per chunk across all groups.

## Split one wide spec across threads

**Enable intra-spec splitting when fitting a single wide spec over few groups,** since one spec on one group otherwise uses a single thread.

1. **Set `shards="auto"` on a wide `marginal` spec** (or an integer like `shards=10` to divide features into ten parallel ranges processed in row blocks). `"auto"` scales the split to feature width and thread count, and leaves narrow specs or per-row [hard windows](../GLOSSARY.md#fitting-a-model) unsplit.
2. **Keep `gram_threads="auto"` on wide `ewridge` or `ew_cov` specs** (or pass an integer cap to limit the threads used per Gram).

Outputs stay bit-for-bit invariant across counts, so saved states resume on any thread count. Measured on 2026-09-25 over 14 threads through `ModelBank.fit_predict` for a single-group `marginal` spec (best of three runs):

| workload | speedup with `shards="auto"` |
|---|---|
| 10,000 features, 9 targets, lags and bins | 4.9× faster |
| single-target moments only | 1.2× faster (fixed per-row bank work does not split) |

See [One wide Gram on several threads](../GRAM.md#one-wide-gram-on-several-threads) for `gram_threads="auto"` benchmarks.

## Search over factor sets in one pass

**Evaluate multiple factor sets in parallel by passing one spec per set into a single `.rheon.fit_predict` call.** Every spec runs in parallel across every group while scanning the Parquet file once.

1. **Construct one spec per factor set,** using distinct spec names.
2. **Pass the full spec list to `.rheon.fit_predict`** (with `save_state=` if you want all fitted models saved together in `grid.state`).
3. **Evaluate and select with `rp.eval.compare_specs`,** choosing each spec's best [grid point](../GLOSSARY.md#grids) on the first half of the stream and scoring it on the second half.

Run this script in a fresh Python process so `POLARS_MAX_THREADS` takes effect at import time (reads `ticks.parquet` from [Example data](../EXAMPLE-DATA.md)):

```python
import os
os.environ["POLARS_MAX_THREADS"] = "8"          # must be set before importing Polars

import polars as pl
from rheon import polars as rp
from itertools import product

# Build six specs: three factor sets, each with and without standardization.
factors = {"mkt": ["x0"], "mkt-sz": ["x0", "x1"], "mkt-sz-val": ["x0", "x1", "x2"]}

def factor_spec(name, features, standardize):
    return rp.spec.ewridge(f"{name}-std{standardize:d}",                  # e.g. "mkt-std0", "mkt-std1"
                           targets=["y"], features=features, clock="t", gap_cap=300.0,
                           group="stock_id", session="session", session_gap=60.0,
                           half_life=[100.0, 1000.0], ridge=[1e-3, 0.1],   # inner half-life x ridge grid
                           standardize=standardize)

specs = [factor_spec(n, f, s) for (n, f), s in product(factors.items(), [False, True])]

# Fit all six specs in a single lazy pass over ticks.parquet.
(pl.scan_parquet("ticks.parquet")
   .rheon.fit_predict(specs, chunk_size=200_000, save_state="grid.state", threads=8)
   .sink_parquet("grid.parquet"))

# Select each spec's best grid point on the first half and score it on the second half.
out = pl.read_parquet("grid.parquet")
half = out.height // 2
first = rp.eval.compare_specs(out.head(half), specs)                 # scores per spec and grid point
second = rp.eval.compare_specs(out.tail(out.height - half), specs)
picks = first.sort("r2", descending=True).group_by("spec", maintain_order=True).first()
best = picks.join(second, on=["spec", "slot", "target"], suffix="_after").sort(pl.col("r2_after").round(3), "spec", descending=[True, False])
for spec_name, r2, after in best.select("spec", "r2", "r2_after").iter_rows():
    print(f"{spec_name:<15} R² {r2:.3f} where chosen, {after:.3f} after")
```

```text
mkt-sz-std0     R² 0.942 where chosen, 0.943 after
mkt-sz-std1     R² 0.942 where chosen, 0.943 after
mkt-sz-val-std0 R² 0.941 where chosen, 0.943 after
mkt-sz-val-std1 R² 0.941 where chosen, 0.943 after
mkt-std0        R² 0.699 where chosen, 0.734 after
mkt-std1        R² 0.699 where chosen, 0.734 after
```

Because `y` in `ticks.parquet` (Example data's `df`) depends on `x0` and `x1`, the `mkt-sz` specs score highest while adding noise feature `x2` lowers `R²`. Normally selecting on a slice overstates future `R²` ([Calibrating a model](../CALIBRATION.md)); here the second half scores higher because the first half includes each fit's [warm-up](../GLOSSARY.md#warm-up-and-readiness).

At scale (2.56M rows across 64 groups, giving `6 × 64` parallel units per chunk), this query dropped from `29.0 s` on 1 thread to `4.3 s` on 14 threads. That benchmark was measured on 2026-09-29 with `scripts/parallel_bench.py`.

## Key parameters

Control bank thread pools, Polars I/O concurrency, intra-spec splitting, and chunk dispatch size with these six settings:

| parameter | default | effect |
|---|---|---|
| `threads` (`ModelBank`, `fit_predict`, `--threads`) | `None` (default pool) | Explicit worker thread count (`1` to `1024`, or host core count); `None` reuses the shared default pool. |
| `RHEON_MAX_THREADS` (env var) | host cores | Sizes the shared default bank pool on first use when `threads=None`; ignored when `threads=` is passed explicitly. |
| `POLARS_MAX_THREADS` (env var) | host cores | Sizes Polars' reader and writer pool; must be set before importing Polars (or `rheon`). |
| `gram_threads` (`ewridge`, `ew_cov`) | `"auto"` | Splits wide `k × k` Gram work (725+ columns, or 256+ with `gram_block_rows`) across idle bank threads; accepts `"auto"` or an integer cap. |
| `shards` (`marginal`) | `None` | Splits wide `marginal` feature pairs across bank threads within a group (`"auto"` or an integer shard count). |
| `chunk_size` (`fit_predict`, `--chunk-size`) | `100,000` | Rows dispatched per parallel chunk; larger chunks amortize dispatch overhead while holding more rows in memory. |

## Check the result

**Verify the active thread count with `rheon.thread_pool_size` and confirm bit-for-bit equality across thread counts.** Calling `rheon.thread_pool_size()` reports the default pool size, while `rheon.thread_pool_size(threads=n)` reports the size a bank with `threads=n` will use without spawning threads. This check uses `ticks.parquet` from [Example data](../EXAMPLE-DATA.md):

```python
import polars as pl
from rheon import polars as rp

spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t",
                       half_life=600.0, gap_cap=300.0, group="stock_id")
one = pl.scan_parquet("ticks.parquet").rheon.fit_predict([spec], threads=1).collect()
four = pl.scan_parquet("ticks.parquet").rheon.fit_predict([spec], threads=4).collect()
print("the same output on 1 and 4 threads:", one.equals(four))
print("threads=4 runs on", rp.thread_pool_size(threads=4), "threads")   # reports count without starting a pool
```

```text
the same output on 1 and 4 threads: True
threads=4 runs on 4 threads
```

**Benchmark your target workload at `threads=1` versus your chosen count.** For 20-feature `ewridge` across 64 groups, throughput scaled 7.3× from 1 to 14 threads on a 14-core machine ([Rows a second at each thread count](../PERFORMANCE.md#rows-a-second-at-each-thread-count)).

| what you see | what it means | what to do |
|---|---|---|
| CPU stays near one core despite `threads=8` | one single-group narrow spec exposes only one parallel work unit | run multiple specs in one bank, add `group=`, pass a `half_life` list, or enable `shards="auto"` / `gram_threads="auto"` on wide specs |
| `POLARS_MAX_THREADS` change has no effect | `os.environ["POLARS_MAX_THREADS"]` ran after importing Polars or `rheon` | set `POLARS_MAX_THREADS` in the shell or before the first import |
| `RHEON_MAX_THREADS` change is ignored mid-process | the shared default pool reads `RHEON_MAX_THREADS` once on first use | pass explicit `threads=n` per bank or query, or start a fresh Python process |
| `ValueError` passing `threads=0` | `0` is refused because `None` selects the default pool | omit `threads` (or pass `threads=None`) for the default pool, or pass an integer `>= 1` |
| peak RAM climbs with high `POLARS_MAX_THREADS` | each Polars reader thread buffers Parquet blocks ahead of the bank | lower `POLARS_MAX_THREADS` while keeping bank `threads=` high ([Bound a run's memory](bound-memory.md#give-polars-fewer-threads-and-the-bank-every-core)) |

When memory pressure — rather than CPU throughput — limits your run, separate Polars reader threads and cap state size in [Bound a run's memory](bound-memory.md); to tune chunk size for dispatch overhead versus RAM, see [Set the chunk size](set-the-chunk-size.md).

## Next steps

Extend this workflow with related guides and references:

- [Bound a run's memory](bound-memory.md) — lower Polars reader concurrency while keeping bank worker threads high.
- [Set the chunk size](set-the-chunk-size.md) — tune `chunk_size` to balance parallel dispatch overhead against RAM.
- [Fit hundreds of features](fit-hundreds-of-features.md) — optimize wide Gram specs with `gram_block_rows`, `gram_threads`, and solve cadences.
- [Where the time and memory go](../explanation/where-the-time-and-memory-go.md) — how bank threading, Gram solves, and Polars I/O scale across cores.
