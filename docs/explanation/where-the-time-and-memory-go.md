<!-- kind: explanation -->
# Where the time and memory go

Understanding how a model bank spends CPU cycles and RAM helps you size chunks, thread counts, and memory budgets without guessing. This guide breaks down per-row compute work, multithreading parallelism, memory buckets, and which knobs fix surprising bottlenecks.

**CPU time goes into model math and per-row bank plumbing, while memory goes into model state, active chunks, delay buffers, and Polars read-ahead.** A [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) maintains one model per [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) and group, processing streams one [chunk](../GLOSSARY.md#the-model-bank-and-what-it-reads) at a time. Tuning thread counts and `chunk_size` affects only speed and memory, never numerical results ([Chunk invariance and streaming](chunk-invariance-and-streaming.md)). For full benchmark methodology and dates, see [Measured performance](../PERFORMANCE.md). For symptom-driven tuning, jump to [What to change when a number surprises](#what-to-change-when-a-number-surprises). All reference benchmarks here ran on a 14-core Apple M4 Pro (10 performance cores, 4 efficiency cores), so absolute rates vary on your hardware.

## Where the time goes

**Bank plumbing around each row takes roughly 60 to 160 ns up to 50 features and one target.** On every row, the bank checks clocks, advances schedules, extracts features, and writes output fields (~2 to 4 ns per field). For 5-feature `ewridge`, that overhead doubles row time (107 ns model step vs. 217 ns through the bank). At 50 features it drops to one-sixth (795 ns vs. 955 ns, [timed against the model step alone](../PERFORMANCE.md#the-banks-work-around-a-row)). Models emitting pairwise outputs like `ew_cov` spend most of wide-row time writing fields.

**Parquet reading is fast — learning dominates total wall time.** This benchmark times four operations over one million synthetic 20-feature rows on your machine: Parquet scan alone, fit-only learning, full `fit_predict`, and frozen serving from saved state:

```python
import time

import numpy as np
import polars as pl
from rheon import polars as rp

# Generate one million 20-feature rows on disk and configure a ridge spec.
rng = np.random.default_rng(9)
n = 1_000_000
features = [f"x{j}" for j in range(20)]
pl.DataFrame(
    {"y": rng.standard_normal(n)} | {f: rng.standard_normal(n) for f in features}
).write_parquet("rows.parquet")
spec = rp.spec.ewridge("ridge", targets=["y"], features=features, half_life=1000.0)


# Helper: measure throughput in millions of rows per second.
def rows_a_second(run):
    start = time.perf_counter()
    run()
    return n / (time.perf_counter() - start) / 1e6


# Time scanning, fit-only learning, fit_predict, and frozen serving independently.
query = pl.scan_parquet("rows.parquet")
bank = rp.ModelBank([spec])
print(f"time to read the file:      {rows_a_second(lambda: query.collect()):.1f} million rows a second")
print(f"time to learn, no output:   {rows_a_second(lambda: bank.fit(query)):.1f} million rows a second")
print(f"time to learn and predict:  {rows_a_second(lambda: query.rheon.fit_predict([spec]).collect()):.1f} million rows a second")
print(f"time to serve from a state: {rows_a_second(lambda: query.rheon.predict(bank).collect()):.1f} million rows a second")
```

```text
time to read the file:      39.4 million rows a second
time to learn, no output:   2.9 million rows a second
time to learn and predict:  2.9 million rows a second
time to serve from a state: 6.5 million rows a second
```

Serving skips Gram updates and solves, pulling further ahead as feature count grows. In this run it ran 2.2× faster at 20 features. On in-memory frames it runs 1.85× faster at 5 features and 2.82× faster at 20 features ([Serving against learning](../PERFORMANCE.md#serving-against-learning)).

**Per-row model complexity scales with feature width.** `ewridge` updates its `k × k` Gram in `O(k²)` time on every row while solving only on schedule, so widening features slows throughput nonlinearly. This script times `ModelBank.fit` over 200,000 rows on disk at 5 features versus 50 features (best of three runs):

```python
import time

import numpy as np
import polars as pl
from rheon import polars as rp

# Generate 200,000 rows of 50 features on disk.
rng = np.random.default_rng(1)
n = 200_000
X = rng.standard_normal((n, 50))
pl.DataFrame(
    {"y": X[:, 0] + rng.standard_normal(n)} | {f"x{j}": X[:, j] for j in range(50)}
).write_parquet("wide.parquet")

# Compare fit-only throughput at 5 features versus 50 features (best of three runs).
for k in (5, 50):
    spec = rp.spec.ewridge("ridge", targets=["y"], features=[f"x{j}" for j in range(k)],
                           half_life=1000.0)
    seconds = []
    for _ in range(3):
        start = time.perf_counter()
        rp.ModelBank([spec]).fit(pl.scan_parquet("wide.parquet"))   # learn every row without building output
        seconds.append(time.perf_counter() - start)
    print(f"time at {k} features: {n / min(seconds) / 1e6:.1f} million rows a second")
```

```text
time at 5 features: 2.8 million rows a second
time at 50 features: 0.9 million rows a second
```

These rates run slower than the in-memory table in [Rows a second for each model](../PERFORMANCE.md#rows-a-second-for-each-model) (especially at 5 features) because they include Parquet decoding from disk.

**Parallelism scales with independent work items per chunk.** Each group's rows depend sequentially on prior rows, so the bank splits each chunk into independent tasks — one per `(spec, group, half_life)`. Its thread pool (separate from Polars' threads) schedules the largest groups first so stragglers do not idle cores. A bank with one spec, one group, and one half-life therefore uses one model thread while Polars handles I/O in parallel. Only wide specs split a single group across multiple threads: `ewridge` and `ew_cov` via `gram_threads` ([One wide Gram on several threads](../GRAM.md#one-wide-gram-on-several-threads)), and `marginal` via `shards`. Everything executes inside one process ([What this is not](../../README.md#what-this-is-not)) with thread-invariant outputs ([Why the thread count cannot change the numbers](chunk-invariance-and-streaming.md#why-the-thread-count-cannot-change-the-numbers), [Use more cores](../how-to/use-more-cores.md), and [Rows a second at each thread count](../PERFORMANCE.md#rows-a-second-at-each-thread-count)).

**Per-chunk dispatch carries fixed overhead, favoring larger chunks on wide schemas.** See [Set the chunk size](../how-to/set-the-chunk-size.md) for wide-frame timings and tuning advice.

**The command-line binary pipelines reading, fitting, and writing concurrently across three stages:**

```text
  Parquet / NDJSON in ──► [ Reader thread ] ──► [ Bank (worker pool) ] ──► [ Writer thread ] ──► output file
                            (1 chunk)             (spec × group tasks)       (1 chunk; + closed_groups thread)
```

The slowest of those three stages sets overall throughput, and setting `RHEON_TIMING=1` prints wait times on both sides. Polars encodes Parquet columns in parallel across its threads, whereas NDJSON encodes on the single writer thread. Wide specs with many output fields can bottleneck the writer. Pass `--output-layout flat` for faster Parquet writes ([Input and output files](../RUNNER.md#input-and-output-files)).

## Where the memory goes

**Bank memory depends on model state and active delay buffers, never on total rows processed.** Every execution path streams chunk by chunk, splitting memory across four buckets:

- **Model state:** capped globally by `max_total_bytes` (1 GiB by default).
- **Chunks in flight:** three chunks on the command line, and a few more in Python.
- **Delay buffers:** rows held under `embargo`, `label_clock`, or [formula targets](../GLOSSARY.md#fitting-a-model), bounded by `max_total_bytes` and `max_held_rows` (with `held_overflow`).
- **Polars read-ahead:** Parquet blocks decoded ahead by Polars' reader ([Why memory stays bounded](chunk-invariance-and-streaming.md#why-memory-stays-bounded) and [Bound a run's memory](../how-to/bound-memory.md)).

**Process RSS can still edge upward over long runs even while bank memory stays flat.** That apparent growth comes from the memory allocator retaining freed pages and from Polars decoding Parquet blocks ahead of the bank. See [Peak memory of each way of running a bank](../PERFORMANCE.md#peak-memory-of-each-way-of-running-a-bank) for measurements at 3M and 12M rows.

**Saving state measures true model footprint directly.** This snippet compares saved state size after 10,000 rows versus 1,000,000 rows for both an ungrouped and a 64-group `ewridge` bank. State size stays flat across a 100× jump in rows and scales strictly with group count:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Generate one million 20-feature rows across 64 groups on disk.
rng = np.random.default_rng(3)
n = 1_000_000
features = [f"x{j}" for j in range(20)]
pl.DataFrame(
    {"g": rng.integers(0, 64, n), "y": rng.standard_normal(n)}
    | {f: rng.standard_normal(n) for f in features}
).write_parquet("long.parquet")

# Measure serialized state size at 10,000 vs. 1,000,000 rows (1 group vs. 64 groups).
for group in (None, "g"):
    spec = rp.spec.ewridge("ridge", targets=["y"], features=features, half_life=1000.0, group=group)
    for rows in (10_000, 1_000_000):
        bank = rp.ModelBank([spec])
        bank.fit(pl.scan_parquet("long.parquet").head(rows))     # fit only without materializing output
        kb = len(bank.save_bytes()) / 1024                        # measure exact state footprint in KB
        print(f"{'64 groups' if group else 'one group'}, after {rows:>9,} rows: state {kb:,.0f} KB")
```

```text
one group, after    10,000 rows: state 11 KB
one group, after 1,000,000 rows: state 11 KB
64 groups, after    10,000 rows: state 589 KB
64 groups, after 1,000,000 rows: state 591 KB
```

**Use a spec's `group=` parameter instead of Polars grouped `rolling` on long streams.** Polars' `.over("group")` and `group_by=` rolling calls materialize every input row in memory, reaching 6.5 GB on 12M rows with `.over("group")` ([Polars' rolling windows against a spec's groups](../PERFORMANCE.md#polars-rolling-windows-against-a-specs-groups)). By contrast, `group=` keeps one compact set of running sums per group.

**Window operators like `rp.ops.ewm_mean` do constant work per row regardless of window length**, buffering only the active window's rows ([Window operator speed and memory](../PERFORMANCE.md#what-a-window-operator-costs)).

## What to change when a number surprises

Match each unexpected speed or memory observation to its underlying cause and tuning knob:

| symptom | primary cause | tuning knob |
|---|---|---|
| slower than [model benchmark rates](../PERFORMANCE.md#rows-a-second-for-each-model) | `O(k²)` per-row Gram updates plus scheduled solves; below ~50 features, bank plumbing matches model time; wide outputs spend time writing fields | `solve_every`, `max_rows_between_solves`; `gram_block_rows` and `gram_threads` for wide `ewridge`; limit `stats` on `ew_cov` |
| grid runs slower than a single model | `ridge` and `feature_sets` share one Gram, while each `half_life` maintains its own instance | trim the number of distinct `half_life` values |
| small chunks run slower than large chunks | per-chunk dispatch overhead (~8 ms just to cross the boundary at 10,000 columns; [Set the chunk size](../how-to/set-the-chunk-size.md)) plus column gather/assembly | increase `chunk_size` (100,000 default in queries/command line; pass explicitly to `df.rheon.fit_predict`) |
| memory grows with file size | Polars Parquet read-ahead (scaled by thread count) plus allocator page retention | lower `POLARS_ROW_GROUP_PREFETCH_SIZE` and `POLARS_MAX_THREADS` |
| `ModelBank.fit_predict` holds more than its output size | multi-group specs buffer ~1× extra output until groups finish; single-group specs hold output plus two buffer sets | pass smaller frames or stream via `lf.rheon.fit_predict` |
| memory spikes after adding a filter | pre-bank filters cause Polars to decode multiple Parquet blocks ahead per thread | filter *after* the bank, or assign weight `0` to excluded rows |
| only one CPU core stays busy | parallelism runs across `(spec, group, half_life)` tasks; rows inside one group run sequentially | add specs or groups, set `RHEON_MAX_THREADS`, or enable `shards` (`marginal`) / `gram_threads` (`ewridge`, `ew_cov`) |
| lazy query trails eager `ModelBank.fit_predict` at many groups | grouping and reassembling Polars-delivered chunks adds overhead (236 ns/row vs. 140 ns/row at 10,000 groups; [query vs. eager bank](../PERFORMANCE.md#a-query-against-the-eager-bank)) | call `ModelBank.fit_predict` directly when frames fit in RAM; use lazy queries otherwise |
| hard-window memory runs high | snapshot ring buffer size (per-ring cap) and bank cap | tune `snapshot_every`, `max_rows_between_snapshots`, `window_budget`, and `max_total_bytes` |
| delay buffer memory grows | rows held in flight for `embargo` or `label_clock` | set `max_held_rows` (with `held_overflow`) and `max_total_bytes` |
| wide `marginal` runs slow or large | quadratic pairs across all targets | trim `cross_lags` and `bins`, set `feature_moments="shared"`, increase `shards` |
| `bocpd` slows down over long runs | active run-length distribution grows with stream age | cap `max_run`, increase `prune_below`, use `covariance_type="diag"`, or keep `max_break_date_error` away from `0`, which holds every run |
| `glm` or `expectile` slows down at higher `k` | default settings solve an $`O(k^3)`$ system on every row | set `solve_every` and `max_rows_between_solves` (plus `refit_rows=0` on clean streams) |
| `ew_class` lags behind other classifiers | `"full"` predictive Student-t factors every class's covariance per row | switch to `"tied"`, `"diag"`, or discrete `likelihood=`, or set `reg_param=0.0` to cache plug-in Gaussian factors |
| `kalman`, `knn_*`, `rcov`, `dependence`, or `dist_fit` runs heavy | per-row UKF sigma points, RBF solves, spot PSD checks, rank scans, or lattice quadrature | use `ukf_rule="scalar_index"` / `share_p=True`, explicit `scale` / `aggregation="mean"`, `spot_kind="plain"` / `psd=False`, fewer `measures` / wider `rank_every_rows`, or continuous `dist_fit` |
| trees, forests, or ensembles spend heavy CPU | calibration grids, frequent split tests, linear leaf models, or ADWIN drift detectors | set `calibration=False`, increase `grace_period`, lower `n_models` / `max_depth`, use `"majority"` / `"mean"` leaves, or on stationary streams keep `method="oza"`, pass `adwin_delta=0.0` (`arf_*`, `amrules`, `"bole"` boosting), or use `hoeffding_tree_*` in place of `hat_*` |
| window operator RAM or CPU | one buffered row queue per distinct `(direction, half_life, window, closed)` group, `O(1)` work per row | align direction, half-life, window length, and `closed` across expressions so they share one queue |
| [formula target](../GLOSSARY.md#fitting-a-model) runs slower than a precomputed column | embedded bank window core runs ~1.6× slower than column form (using less RAM) | precompute via `with_windows(..., like=spec)` when speed beats memory |
| learning runs slower than serving | `predict` skips state updates and solves | use `predict` whenever new rows should not update the model |

For the full catalog of per-model and bank-level compute switches and their accuracy trade-offs, see [Turning off expensive calculations](../PERFORMANCE.md#turning-off-expensive-calculations-when-you-do-not-need-them).
