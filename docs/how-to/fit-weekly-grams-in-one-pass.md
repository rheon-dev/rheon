<!-- kind: how-to -->
# Keep a Gram per block in one pass, and fit from it

Accumulate one [Gram](../GLOSSARY.md#fitting-a-model) per time block (such as an hour or a week) in a single streaming pass over disk, then run your first pooled least-squares fits directly from those Grams without re-reading rows.

Start here when building a Gram workflow. Once you have per-block Grams, sibling guides cover [pooling and aging blocks](pool-grams.md), [tuning a ridge grid](fit-a-ridge-from-a-gram.md), [checking collinearity](check-a-fit-is-determined.md), [selecting stable columns across weeks](select-columns-stably-over-weeks.md), [fitting per-block slopes](fit-per-block-coefficients.md), and [saving or compacting Grams](read-grams-from-saved-files.md). Three models — `ewridge`, `lasso`, and `ew_cov` — store a Gram that supports every least-squares fit on their columns ([How a Gram stands in for the rows](../GRAM.md#how-a-gram-stands-in-for-the-rows)).

## Prerequisites

You need rheon with Polars and NumPy, plus a column identifying each block:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`). `bank.gram(spec)` returns NumPy arrays, and `rheon.gram` fits from them.
- [Example data](../EXAMPLE-DATA.md) built. The first recipe reads `lf`, a [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) over `ticks.parquet` with 400 minute-spaced rows (`ts`), five features, and target `y` equal to `1 + 2·x0 − x1` plus noise.
- A block identifier column, or a timestamp you truncate inside the query (such as `pl.col("ts").dt.truncate("1h")`).

## Keep a Gram per block, and fit from them

One streaming pass accumulates every block's Gram, and every follow-on fit reads only those compact summaries.

1. **Create the block column in the query** with Polars' `with_columns` before feeding the [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads).
2. **Pass it as `group=` on the spec** so the bank keeps one Gram per block. Set `half_life=float("inf")` for unweighted least-squares sums and `solve_every=float("inf")` so the pass solves only on each target's initial rows.
3. **Stream the input with `bank.fit`,** which learns every row without building an output frame.
4. **Extract the Grams with `bank.gram(name)`.** It returns one dictionary of NumPy arrays per block, sorted oldest first.
5. **Pool any blocks with `rheon.gram.merge`, fit with `rheon.gram.solve`,** and compute standard errors and t statistics with `rheon.gram.coef_stats`.

This recipe reads `lf` once (from [Example data](../EXAMPLE-DATA.md)) to build eight hourly Grams over five features. It pools all 400 rows to recover `1 + 2·x0 − x1` with t statistics, then fits a morning-only feature subset in one extra call:

```python
# 1 to 3. Stream lf once to accumulate one unweighted Gram per hour.
features = ["x0", "x1", "x2", "signal_a", "signal_b"]
hours = rp.spec.ewridge(
    "hours", targets=["y"], features=features, group="hour",   # one independent Gram per hour
    half_life=float("inf"), solve_every=float("inf"),          # equal row weights; skip periodic solves
)
bank = rp.ModelBank([hours])
bank.fit(lf.with_columns(hour=pl.col("ts").dt.truncate("1h")))   # derive the hour block lazily
hourly = bank.gram("hours")                 # 4. list of hourly Gram dicts, oldest first

# 5. Pool all hours into one least-squares fit, then refit a feature subset on the first three hours.
pooled = rp.gram.merge(hourly)              # Gram covering every row across all eight hours
coef = rp.gram.solve(pooled)                # least-squares intercept followed by feature slopes
t = rp.gram.coef_stats(pooled, coef)["t"]   # classical t statistics from the Gram
print(f"{len(hourly)} hourly Grams, pooled over {pooled['weight_sum']:.0f} rows")
for name, b, tb in zip(pooled["columns"], coef, t):
    print(f"{name:>9} {b:+.2f}  t {tb:+6.1f}")
morning = rp.gram.solve(rp.gram.merge(hourly[:3]), features=["x0", "x1"])   # pool any hours and any feature subset
print("x0 and x1 before 12:00:", " ".join(f"{b:+.2f}" for b in morning[1:3]))
```

```text
8 hourly Grams, pooled over 400 rows
intercept +0.99  t  +39.1
       x0 +1.99  t  +78.3
       x1 -1.01  t  -39.9
       x2 -0.03  t   -1.0
 signal_a +0.02  t   +0.6
 signal_b +0.03  t   +1.3
x0 and x1 before 12:00: +2.00 -1.05
```

## Keep weekly Grams of hundreds of features

Scale the pattern from [Keep a Gram per block, and fit from them](#keep-a-gram-per-block-and-fit-from-them) to wide streams on disk with hundreds or thousands of features by using weekly blocks and these settings:

| setting | value in recipe | purpose |
|---|---|---|
| `group` | `"week"` via `pl.col("ts").dt.truncate("1w")` | maintains a separate state and Gram for each week |
| `half_life` | `float("inf")` | weights every row equally so weekly Grams hold least-squares sums and pool directly |
| `solve_every` | `float("inf")` | prevents row-by-row solves (the default when `half_life=float("inf")`), solving only on initial rows |
| `target_gaps` | `"pairwise"` | keeps one Gram per block regardless of which rows each target misses, ensuring identical targets across blocks |
| `gram_block_rows` | `256` | combines 256 rows into one matrix product, running 5.1× to 6.6× faster from 256 to 2,000 features ([Add rows to the Gram in blocks](fit-hundreds-of-features.md#add-rows-to-the-gram-in-blocks)) |
| `gram_threads` | omitted (`"auto"`) | splits wide Gram work across idle bank threads ([Run the Gram's work on idle threads](fit-hundreds-of-features.md#run-the-grams-work-on-idle-threads)) |
| `group_close` | omitted here; `"monotone"` for ordered weeks with integer keys via `.dt.date().cast(pl.Int32)` | closes each finished week as the next starts and writes all closed Grams to disk via `closed_groups=` on `fit` ([Read Grams from saved files](read-grams-from-saved-files.md)) |

1. **Derive the week column lazily** using `pl.col("ts").dt.truncate("1w")` in `with_columns`.
2. **Build the spec with the wide-pass settings** from the table.
3. **Run `bank.fit`** over the lazy query.
4. **Extract the weekly Grams with `bank.gram(name)`,** oldest first.
5. **Pool any set of weeks with `rheon.gram.merge`.**

**Each block's Gram holds `k²` entries regardless of row count.** A 201-column co-moment matrix takes 323,208 bytes whether a week has 504 rows or one million. At 10,000 columns, one float64 block takes 800 MB, so 38 weekly blocks over 9.5 million rows require 30 GB. Because a bank holds every open group's Gram (about `8k²` bytes each), use `group_close="monotone"` with `bank.fit_predict_batches(lf)` and write `bank.closed_groups()` per chunk when total Grams exceed RAM ([Read Grams from saved files](read-grams-from-saved-files.md)). To cut what `gram()` exports by 2× to 4×, see [Store a compact Gram](store-a-compact-gram.md).

**Pick a block granularity that matches every split you intend to run.** Weekly blocks let you pool arbitrary week spans, hold out the final ten weeks, or inspect week-to-week slope stability. Daily blocks give finer splits at seven times the Gram storage.

**Use `target_gaps="pairwise"` only when targets share the same non-null rows, or when target gaps are independent of features.** Under the default `target_gaps="own_rows"`, each distinct pattern of target gaps produces its own Gram with a different `targets` list, and `rheon.gram.merge` refuses Grams whose `targets` differ. With `own_rows`, pool only blocks sharing the same `targets` list ([`ewridge`](../MODELS.md#ewridge--exponentially-weighted-ridge-regression) details both modes).

This standalone recipe generates 40 weeks of 200 correlated features (with six active slopes), builds weekly Grams in one pass, pools all 40 weeks, and checks the result against full in-memory least squares:

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from rheon import polars as rp

# Generate 40 weeks (1 row every 20m) of 200 features in 40 correlated families of 5 (r = 0.5).
# Six features drive y; x25's true slope varies randomly each week around 0.15.
rng = np.random.default_rng(7)
n_weeks, per_week, k = 40, 504, 200
n = n_weeks * per_week
x = 0.7 * (rng.standard_normal((n, k)) + np.repeat(rng.standard_normal((n, k // 5)), 5, axis=1))
b25 = 0.15 + 0.3 * rng.standard_normal(n_weeks)
y = x[:, [0, 5, 10, 15, 20]] @ [0.5, 0.4, 0.3, 0.2, 0.1] + b25.repeat(per_week) * x[:, 25]
y += rng.standard_normal(n)
features = [f"x{j}" for j in range(k)]

# Write timestamped rows to Parquet so the pass scans them lazily.
start = datetime(2025, 1, 6)  # Monday start
ts = pl.datetime_range(start, start + timedelta(minutes=20 * (n - 1)), "20m", eager=True)
pl.DataFrame({"ts": ts, **dict(zip(features, x.T)), "y": y}).write_parquet("weeks.parquet")

# 1 to 4. Stream the Parquet file once to accumulate one blocked Gram per week.
lf = pl.scan_parquet("weeks.parquet").with_columns(week=pl.col("ts").dt.truncate("1w"))
spec = rp.spec.ewridge(
    "blocks", targets=["y"], features=features, group="week",
    half_life=float("inf"), solve_every=float("inf"), target_gaps="pairwise", gram_block_rows=256,
)
bank = rp.ModelBank([spec])
bank.fit(lf)  # learn every row without materializing an output frame
blocks = bank.gram("blocks")  # one Gram dict per week, oldest first

# Inspect one weekly block's weight, Kish sample size, and matrix byte footprint.
first = blocks[0]
print(f"{len(blocks)} blocks, the first for the week of {first['group'][:10]}")
print(f"weight_sum {first['weight_sum']:.0f} and n_kish {first['n_kish']:.0f}: its rows, weighed alike")
print(f"comoments {first['comoments'].shape}: {first['comoments'].nbytes:,} bytes a block")

# 5. Pool all 40 weekly Grams, solve least squares, and compute classical t statistics.
pooled = rp.gram.merge(blocks)  # combined Gram of all 20,160 rows
coef = rp.gram.solve(pooled)  # intercept followed by x0..x199
stats = rp.gram.coef_stats(pooled, coef)

# Print recovered slopes and t statistics for the six planted features.
columns = pooled["columns"]
print(f"pooled over {pooled['weight_sum']:,.0f} rows:")
print(f"{'column':>6} {'truth':>6} {'coef':>6} {'t':>6}")
truth = {"x0": 0.5, "x5": 0.4, "x10": 0.3, "x15": 0.2, "x20": 0.1, "x25": b25.mean()}
for name, b in truth.items():
    i = columns.index(name)
    print(f"{name:>6} {b:>6.3f} {coef[i]:>6.3f} {stats['t'][i]:>6.1f}")

# Check how many of the 194 noise features exceed |t| > 3.
rest = np.abs([stats["t"][columns.index(f)] for f in features if f not in truth])
print(f"the other {len(rest)} columns: {(rest > 3).sum()} with |t| above 3, the largest {rest.max():.1f}")

# Verify the pooled Gram fit against direct NumPy lstsq on the raw rows.
rows = pl.read_parquet("weeks.parquet")
design = np.column_stack([np.ones(n), rows.select(features).to_numpy()])
by_rows = np.linalg.lstsq(design, rows["y"].to_numpy(), rcond=None)[0]
print(f"the pooled fit and least squares on the rows agree within 1e-12: {np.abs(coef - by_rows).max() < 1e-12}")
```

```text
40 blocks, the first for the week of 2025-01-06
weight_sum 504 and n_kish 504: its rows, weighed alike
comoments (201, 201): 323,208 bytes a block
pooled over 20,160 rows:
column  truth   coef      t
    x0  0.500  0.489   50.0
    x5  0.400  0.389   39.6
   x10  0.300  0.297   30.5
   x15  0.200  0.196   20.3
   x20  0.100  0.100   10.4
   x25  0.186  0.196   20.3
the other 194 columns: 1 with |t| above 3, the largest 3.1
the pooled fit and least squares on the rows agree within 1e-12: True
```

Each unweighted block's `weight_sum` and `n_kish` both equal its 504 rows (and `target_n_kish` preserves accurate Kish counts even under extreme weights or after ~500 half-lives of decay). Pooling all 40 weeks matches NumPy's `lstsq` on all 20,160 rows within 1e-12 on every coefficient, recovering each planted slope within roughly one standard error. Among the 194 noise columns, only one exceeds `|t| > 3` (3.1), matching chance expectations.

Look closely at `x25`: its slope is redrawn each week around 0.15 (averaging 0.186 across these 40 weeks), yet its pooled t (20.3) looks identical to constant-slope `x15` (20.3). To separate steady slopes from fluctuating ones using the same 40 Grams, see [Fit per-block coefficients](fit-per-block-coefficients.md).

## Check that it worked

**With unit row weights, the pooled Gram's `weight_sum` equals the total rows processed** (400 in the hourly example and 20,160 in the weekly example). `rheon.gram.solve` matches in-memory least squares within floating-point rounding (`1e-12` in [Keep weekly Grams of hundreds of features](#keep-weekly-grams-of-hundreds-of-features)).

| symptom | cause | fix |
|---|---|---|
| `rheon.gram.merge` refuses blocks with differing `targets` | under `target_gaps="own_rows"`, each gap pattern creates a separate Gram per block | pool only Grams sharing the same `targets` list, or switch to `target_gaps="pairwise"` where valid |
| the pass runs out of memory | the bank holds a `k²` Gram for every open block | cast the week key to integer days (`.dt.date().cast(pl.Int32)`), set `group_close="monotone"`, iterate `bank.fit_predict_batches(lf)`, and flush `bank.closed_groups()` per chunk ([Close groups](close-groups.md), [Read Grams from saved files](read-grams-from-saved-files.md)) |
| `bank.coef()` disagrees with `rheon.gram.solve` | `solve_every=float("inf")` left `bank.coef()` frozen at the initial solve | solve directly from `bank.gram()` with `rheon.gram.solve` |

## Go on from the Grams

[Wide fits from Grams](../GRAM.md) explains the math behind Gram sufficiency, what each Gram contains, and which tasks require raw rows. It opens with a complete task table linking every follow-on Gram how-to.
