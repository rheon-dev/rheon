<!-- kind: how-to -->
# Fit hundreds of features

Speed up wide `ewridge` or `ew_cov` passes where maintaining the `k × k` [Gram](../GLOSSARY.md#fitting-a-model) dominates runtime. Buffer rows into blocked matrix products (`gram_block_rows`) and split Gram work across idle bank threads (`gram_threads`).

To accumulate one Gram per time block and fit models offline afterward, see [Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md). To shrink the memory footprint of exported wide Grams, see [Choose a compact form](read-grams-from-saved-files.md#choose-a-compact-form).

## Prerequisites

You need rheon with Polars and NumPy, plus a wide feature set:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`). The benchmark recipe builds its own data.
- An `ewridge` spec with at least 256 columns (features plus intercept). Both `ewridge` and `ew_cov` accept `gram_threads`, while `gram_block_rows` applies to `ewridge` alone.
- A multi-core machine for `gram_threads`.

Adding a row to a `k`-feature Gram takes `O(k²)` work, dominating runtime at a thousand features. [One wide Gram on several threads](../GRAM.md#one-wide-gram-on-several-threads) explains why parallelizing that step stays exact to the bit and how `"auto"` selects thread counts.

## Add rows to the Gram in blocks

Use `gram_block_rows=256` whenever `ewridge` fits hundreds or thousands of features. Instead of adding one row at a time, it buffers 256 rows and applies one matrix product.

1. **Set `gram_block_rows=256` on the spec.** Smaller blocks leave the matrix product underutilized. Larger blocks add little speed while holding more rows in state.
2. **Space out solves so blocks can fill.** Every solve flushes the buffer to bring the Gram current, so blocking only accelerates rows between solves. Under `half_life=float("inf")`, set `solve_every=float("inf")` with a row cap like `max_rows_between_solves=1000`, or omit the cap when fitting from `bank.gram()` after the pass. The spec rejects `gram_block_rows` if solves occur on every row, if `window_size` is set, or if buffered rows would exceed 256 MiB.

Measured throughput speed-ups (rows learned per second vs. row-by-row) on one thread with no solves on a 14-core Apple M4 Pro. Timings cover `ewridge`'s full step (prediction, cross-moments, and Gram) with one target, an intercept, and a 5,000-row half-life:

| features | `gram_block_rows=256` vs. row-by-row |
|---:|---:|
| 256 | 5.1× |
| 1,000 | 6.6× |
| 2,000 | 5.9× |

Solving every 512 rows lowers those speed-ups to roughly 4× because solves take unchanged time. Blocking preserves `weight_sum`, prediction timing, and [chunk invariance](../explanation/chunk-invariance-and-streaming.md). Coefficients match the row-by-row fit to floating-point rounding rather than to the bit, because the matrix product sums entries in a different order.

## Run the Gram's work on idle threads

Use `gram_threads` when a bank has few active groups per chunk, leaving CPU cores idle. For example, a time-ordered bank keeping weekly Grams often sees only one week's group inside a [chunk](../GLOSSARY.md#the-model-bank-and-what-it-reads).

1. **Keep the default `gram_threads="auto"`, or pass an integer cap.** `"auto"` splits a group's Gram work across the bank's threads only when active `(spec, group)` work leaves at least half the threads idle, avoiding overhead when many groups already saturate all cores. An integer cap such as `gram_threads=8` lets one group use up to eight of the bank's threads regardless of group count, without spawning extra threads beyond the bank's pool.
2. **Size the bank's total threads with `threads=`** ([Set the bank's thread count](use-more-cores.md#set-the-banks-thread-count)), or keep the default of one per core.

Parallelizing Gram work helps above 256 columns with `gram_block_rows`, and from 725 columns without it. Below those cutoffs, a block product is a single tile and row-by-row work stays memory-bound on one thread. Output stays identical to the bit at every thread count.

Measured speed-ups on eight threads versus one thread on the same 14-core Apple M4 Pro (at a 1-minute load average of 7 to 16):

| workload (8 threads vs. 1) | speed-up |
|---|---:|
| single Gram's 256-row block product alone at 2,000 columns | 6.1× |
| full bank at 2,000 columns (1 target, float32 inputs, `half_life=float("inf")`, no solves, `target_gaps="pairwise"`, `gram_block_rows=256`) | 3.9× |
| single Gram's row-by-row step alone (no `gram_block_rows`) at 1,000 to 10,000 columns | 2.2× to 3.1× |

Full-bank speed-ups trail the raw block product because reading columns and per-row `O(k)` work stay single-threaded. Over 10,000 features and 9.5 million rows, the block product alone drops from about 7.1 hours on one thread to 1.1 hours on eight.

## Time a wide stream by row, blocked, and on eight threads

This script streams 4,096 rows of 1,000 float32 features three ways: row-by-row, blocked by 256 on one thread, and blocked by 256 on eight threads. It then verifies bit equality across thread counts and accuracy against planted coefficients:

<details>
<summary>Generate synthetic input data (<code>wide.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 4,096 rows of 1,000 float32 features; y sums the first 10 features plus noise.
rng = np.random.default_rng(3)
n, k = 4_096, 1_000
x = rng.standard_normal((n, k), dtype=np.float32)
y = x[:, :10].sum(axis=1) + rng.standard_normal(n, dtype=np.float32)
features = [f"x{j}" for j in range(k)]
pl.DataFrame({**dict(zip(features, x.T)), "y": y}).write_parquet("wide.parquet")
```

</details>

```python
import time

import numpy as np
import polars as pl

from rheon import polars as rp

# Fit the same stream three ways without solves, recording each Gram and elapsed time.
grams, seconds = {}, {}
for way, block_rows, threads in [("by row", None, 1), ("blocked", 256, 1), ("blocked, 8", 256, 8)]:
    spec = rp.spec.ewridge(
        "wide", targets=["y"], features=features, half_life=float("inf"), solve_every=float("inf"),
        gram_block_rows=block_rows, gram_threads=threads,
    )
    bank = rp.ModelBank([spec])
    t0 = time.perf_counter()
    bank.fit(pl.scan_parquet("wide.parquet"))
    seconds[way] = time.perf_counter() - t0
    grams[way] = bank.gram("wide")[0]

# Report timings, verify bit equality across thread counts, and check recovered slopes.
print("time: " + ", ".join(f"{s:.2f} s {way}" for way, s in seconds.items()))
same = grams["blocked"]["comoments"].tobytes() == grams["blocked, 8"]["comoments"].tobytes()
print(f"the blocked Gram on 1 thread and on 8, bit for bit: {same}")
by_row, blocked = rp.gram.solve(grams["by row"]), rp.gram.solve(grams["blocked"])
print(f"the blocked fit and the row-by-row fit agree within 1e-12: {np.abs(by_row - blocked).max() < 1e-12}")
print("x0 to x2, planted 1, found " + ", ".join(f"{b:.2f}" for b in blocked[1:4]))
print(f"the 990 features with no effect: the largest |coefficient| {np.abs(blocked[11:]).max():.2f}")
```

```text
time: 0.39 s by row, 0.13 s blocked, 0.06 s blocked, 8
the blocked Gram on 1 thread and on 8, bit for bit: True
the blocked fit and the row-by-row fit agree within 1e-12: True
x0 to x2, planted 1, found 1.00, 0.99, 0.98
the 990 features with no effect: the largest |coefficient| 0.05
```

Blocking cuts runtime by roughly 3× over row-by-row learning, and eight threads halve it again. Elapsed times include Parquet reading and single-threaded `O(k)` work, so results vary by machine (these numbers were measured on a 14-core machine at a load average near 5). The 1-thread and 8-thread blocked Grams match bit for bit, the blocked fit matches the row-by-row fit within 1e-12, and the planted slopes recover within 0.02.

## Key parameters

Tune blocked Gram matrix products, solve frequency, and multi-thread Gram work with these core parameters:

| parameter | default | effect |
|---|---|---|
| `gram_block_rows` (`ewridge`) | `None` (`0`, off) | Buffers that many rows into one blocked matrix product; set `256` for wide streams (refused if solving every row or with `window_size`). |
| `gram_threads` (`ewridge`, `ew_cov`) | `"auto"` (`None`) | Caps bank threads used per wide Gram; `"auto"` parallelizes only when at least half the bank's threads are idle. |
| `solve_every` | `None` (by weight) | Clock spacing between solves; set `float("inf")` when fitting offline from `bank.gram()` so blocks fill cleanly. |
| `max_rows_between_solves` | `None` (off) | Maximum rows between solves regardless of clock; set above `gram_block_rows` (such as `1000`) to keep blocking effective. |
| `threads` (on `ModelBank` / `fit_predict`) | `None` (one per core) | Sizes the bank's thread pool that `gram_threads` draws from. |
| `target_gaps` (`ewridge`) | `"own_rows"` | Set `"pairwise"` when multi-target nulls differ across rows and one shared Gram fits all targets. |

## Check the result

**Verify that 1-thread and multi-thread Grams match bit for bit** and compare timings on your own Parquet files.

| what you see | what it means | what to do |
|---|---|---|
| `gram_block_rows` is refused | the spec solves on every row (the default under `half_life=float("inf")` or `lam`) or sets `window_size` | set a solve spacing such as `solve_every=float("inf")` (optionally with a row cap), and remove `window_size` |
| no speed-up from blocking | frequent solves dominate runtime because solves take the same time either way | solve less often, or compute fits from `bank.gram()` with `rheon.gram` after the pass |
| no speed-up from `gram_threads` | active groups already saturate all threads so `"auto"` stays at 1, or column count is at most 256 (blocked) or under 725 (unblocked) | no thread gain available for the Gram; see [Use more cores](use-more-cores.md) for other parallelization options |
| blocked and row-by-row fits differ in the last digits | blocked matrix products sum terms in a different order | expected; both agree to floating-point rounding |

When feature count `k` is too large to hold a `k × k` Gram in memory or per-row latency must stay `O(k)`, switch to `sgd` in [Choose a learning rate](choose-a-learning-rate.md) or `ftrl` in [Choose FTRL penalties](choose-ftrl-penalties.md).

## Next steps

Extend this workflow with related guides and references:

- [Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md) — accumulate weekly Grams with `group_close="monotone"` and pool blocks afterward.
- [Choose a compact form](read-grams-from-saved-files.md#choose-a-compact-form) — store exported wide Grams in `float32` or `packed` layout.
- [Use more cores](use-more-cores.md) — size `threads=` across multi-group and multi-spec banks.
- [One wide Gram on several threads](../GRAM.md#one-wide-gram-on-several-threads) — why multi-thread Gram updates stay exact to the bit.
