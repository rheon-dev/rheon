<!-- kind: how-to -->
# Keep a Gram per block in one pass, and fit from it

Accumulate one [Gram](../GLOSSARY.md#fitting-a-model) per time block in a single streaming pass over disk, then pool blocks, age decayed blocks, remove block levels, and run least-squares fits without re-reading rows. Three models — `ewridge`, `lasso`, and `ew_cov` — store a Gram that supports every least-squares fit on their columns ([How a Gram stands in for the rows](../GRAM.md#how-a-gram-stands-in-for-the-rows)).

## Prerequisites

Prepare the following before accumulating and pooling per-block Grams:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`). `bank.gram(spec)` returns NumPy arrays, and `rheon.gram` fits from them.
- [Example data](../EXAMPLE-DATA.md) built. The first recipe reads `lf`, a [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) over `ticks.parquet` with 400 minute-spaced rows (`ts`), five features, and target `y` equal to `1 + 2·x0 − x1` plus noise.
- A block identifier column, or a timestamp you truncate inside the query (such as `pl.col("ts").dt.truncate("1h")` or `pl.col("ts").dt.truncate("1w")`).
- Disjoint row sets across blocks. `rheon.gram.merge` cannot detect overlap, so any row present in two blocks is double-counted.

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

Scale the pattern to wide disk streams by setting `group="week"`, `target_gaps="pairwise"`, and `gram_block_rows=256` (summarized in [Key parameters](#key-parameters)).

1. **Derive the week column lazily** using `pl.col("ts").dt.truncate("1w")` in `with_columns`.
2. **Build the spec with the wide-pass settings** (`half_life=float("inf")`, `solve_every=float("inf")`, `target_gaps="pairwise"`, `gram_block_rows=256`).
3. **Run `bank.fit`** over the lazy query.
4. **Extract the weekly Grams with `bank.gram(name)`,** oldest first.
5. **Pool any set of weeks with `rheon.gram.merge`.**

**Each block's Gram holds `k²` entries regardless of row count.** A 201-column co-moment matrix takes 323,208 bytes whether a week has 504 rows or one million. At 10,000 columns, one float64 block takes 800 MB, so 38 weekly blocks over 9.5 million rows require 30 GB. When total Grams exceed RAM, flush completed blocks to disk with `group_close="monotone"` and `bank.fit_predict_batches(lf)` ([Read Grams from saved files](read-grams-from-saved-files.md)), or export compact `float32` / `packed` Grams ([Choose a compact form](read-grams-from-saved-files.md#choose-a-compact-form)).

**Pick a block granularity that matches every split you intend to run.** Weekly blocks let you pool arbitrary week spans, hold out the final ten weeks, or check week-to-week slope stability. Daily blocks give finer splits at seven times the Gram storage.

**Use `target_gaps="pairwise"` only when targets share the same non-null rows, or when target gaps are independent of features.** Under the default `target_gaps="own_rows"`, each pattern of target gaps produces its own Gram with a different `targets` list, and `rheon.gram.merge` refuses Grams whose `targets` differ. With `own_rows`, pool only blocks sharing the same `targets` list ([`ewridge`](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) details both modes).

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

Each unweighted block's `weight_sum` and `n_kish` both equal its 504 rows, and `target_n_kish` preserves accurate Kish counts even under extreme weights or after 500 half-lives of decay. Pooling all 40 weeks matches NumPy's `lstsq` on all 20,160 rows within 1e-12 on every coefficient. Look closely at `x25`: its slope is redrawn each week around 0.15 (averaging 0.186), yet its pooled t (20.3) matches constant-slope `x15` (20.3). To separate steady slopes from fluctuating ones using the same 40 Grams, see [Fit each block alone, and read the spread](select-columns-stably-over-weeks.md#fit-each-block-alone-and-read-the-spread).

## Pool blocks, and score a fit on blocks held out

Pool disjoint subsets of unweighted blocks with `rheon.gram.merge` to fit on one span and evaluate mean squared error on held-out blocks without touching raw rows. [Pooling blocks](../GRAM.md#pooling-blocks) gives the Chan–Golub–LeVeque pairwise formula behind `rheon.gram.merge`. It pools weights at any scale (even below `1.5e-154` or above `1.3e154`), ignores zero-weight parts safely, and keeps `target_n_kish` accurate across extreme scales. In union mode (`within=False`), Python's `rheon.gram.merge` squares pooled weight as `total**2` while Rust's `rheon.gram.solve_subsets` computes `total * total`, agreeing within 1 ULP.

1. **Pool the fitting blocks with `rheon.gram.merge(blocks[:30])`** to obtain the Gram of all their rows.
2. **Fit coefficients with `rheon.gram.solve`,** returning the intercept followed by feature slopes.
3. **Pool the held-out blocks with `rheon.gram.merge(blocks[30:])`.**
4. **Score the fit directly on the held-out Gram** using `mean_squared_error`, reading only Gram arrays ([Every least-squares fit is a function of the Gram](../GRAM.md#every-least-squares-fit-is-a-function-of-the-gram)).

Continuing from `blocks` and `weeks.parquet` above, fit weeks 1–30, score weeks 31–40 from their pooled Gram, and verify against raw held-out rows:

```python
# Step 4 helper: exact MSE on any Gram whose target is present on every row.
def mean_squared_error(g, coef):
    """A fit's mean squared error over the rows behind g, from g's arrays alone, for a target on every row."""
    b0, b = coef[0], coef[1:]
    gap = g["cross_moments"][0][0] - b0 - g["means"][1:] @ b  # target mean minus fitted mean
    spread = g["target_vars"][0] - 2 * b @ g["cross_centered"][0][1:] + b @ g["comoments"][1:, 1:] @ b
    return spread + gap**2


# 1 to 3. Pool weeks 1-30 to fit and weeks 31-40 to score out-of-sample.
train = rp.gram.merge(blocks[:30])  # weeks 1 to 30
held_out = rp.gram.merge(blocks[30:])  # weeks 31 to 40
coef = rp.gram.solve(train)
print(f"weeks 1-30: {train['weight_sum']:,.0f} rows, error {mean_squared_error(train, coef):.4f} in sample")
print(f"weeks 31-40: {held_out['weight_sum']:,.0f} rows, error {mean_squared_error(held_out, coef):.4f} held out")

# Verify the Gram-based held-out MSE directly against the raw rows of weeks 31-40.
rows = pl.read_parquet("weeks.parquet").filter(pl.col("ts") >= start + timedelta(weeks=30))
pred = coef[0] + rows.select(features).to_numpy() @ coef[1:]
print(f"from the rows of weeks 31-40: {np.mean((rows['y'].to_numpy() - pred) ** 2):.4f}")
```

```text
weeks 1-30: 15,120 rows, error 1.0912 in sample
weeks 31-40: 5,040 rows, error 1.1337 held out
from the rows of weeks 31-40: 1.1337
```

The Gram-based held-out MSE matches the raw-row computation to every printed digit (`1.1337` vs. `1.0912` in sample). Reading `cross_centered` keeps `mean_squared_error` accurate even when feature means sit far from zero.

## Age decayed blocks before you pool them

**Under a finite half-life, age every block to the end of the pooled span before calling `rheon.gram.merge`.** Each block stores weights relative to its own final row. Pooling unaged blocks weights an old week as heavily as the latest week, overweighted by the decay elapsed since that block ended.

1. **Read each block's final clock from `bank.groups(name)["clock_last"]`,** which aligns with `gram()`'s block order.
2. **Compute each block's decay factor `0.5 ** (dt / half_life)`,** where `dt` is the capped clock distance from the block's last row to the stream's last row. When no clock step exceeds `gap_cap`, `dt` equals the plain clock difference. Otherwise, sum `min(step, gap_cap)` across steps after the block's last row.
3. **Scale `weight_sum` and `target_weights` by that decay factor.** Leave `means`, `comoments`, and `n_kish` untouched — weighted averages and Kish sizes are invariant to uniform weight scaling.
4. **Pool the aged copies with `rheon.gram.merge`.**

Reusing `weeks.parquet` above, run two 4-week half-life specs in one pass — one grouped by week and one ungrouped across the full stream — and compare unaged vs. aged pooling against the full-stream fit:

```python
# Fit two decayed specs in one pass: one Gram per week and one Gram across the full stream.
lf = pl.scan_parquet("weeks.parquet").with_columns(week=pl.col("ts").dt.truncate("1w"))
decayed = dict(
    targets=["y"], features=features, clock="ts", gap_cap="1h", half_life="4w",
    solve_every=float("inf"),
)
bank = rp.ModelBank(
    [rp.spec.ewridge("by_week", group="week", **decayed), rp.spec.ewridge("whole", **decayed)]
)
bank.fit(lf)
decayed_blocks, whole = bank.gram("by_week"), bank.gram("whole")[0]

# 1 to 3. Age each weekly block's weights to the final timestamp of the stream.
last = bank.groups("by_week")["clock_last"]  # final clock per week, aligned with blocks
aged = []
for block, end in zip(decayed_blocks, last):
    decay = 0.5 ** ((last.max() - end) / timedelta(weeks=4))  # 0.5 ** (dt / half_life)
    aged.append(
        dict(block, weight_sum=block["weight_sum"] * decay, target_weights=block["target_weights"] * decay)
    )

# 4. Compare unaged vs. aged weekly pooling against the single full-stream Gram.
for how, parts in [("as they are", decayed_blocks), ("aged", aged)]:
    gap = np.abs(rp.gram.solve(rp.gram.merge(parts)) - rp.gram.solve(whole)).max()
    shown = "below 1e-12" if gap < 1e-12 else f"{gap:.3f}"
    print(f"40 weeks pooled {how}: the largest gap from the whole stream's coefficients is {shown}")
```

```text
40 weeks pooled as they are: the largest gap from the whole stream's coefficients is 0.085
40 weeks pooled aged: the largest gap from the whole stream's coefficients is below 1e-12
```

Without aging, early weeks carry full weight and shift coefficients by up to `0.085`. After aging each block's weights to the stream end, the pooled Gram matches the continuous full-stream fit within `1e-12`.

## Pool within blocks to leave their levels out

**Pool with `within=True` to measure how features drive the target *inside* each block, without spurious correlation from drifting block levels.** In a union merge, chance correlation across 40 weekly means enters the co-moments while standard errors divide by every row as if every row confirmed it. To test whether weekly *levels* co-move, run a 40-row regression of weekly `target_means` on weekly `means` instead.

1. **Pool with `rheon.gram.merge(blocks, within=True)`.** This averages each block's demeaned moments, producing the fixed-effects estimator with an implicit intercept per block.
2. **Fit with `rheon.gram.solve`.** The intercept comes back `nan` because each block absorbed its own level — the same holds for every `rheon.gram` fitter on a within-pooled Gram.
3. **Compute standard errors with `rheon.gram.coef_stats`.** It uses `n − p − B` degrees of freedom, where `p` is the feature count and `B` is the count of non-empty blocks stored in `within_parts` (and per target in `target_within_parts`).
4. **For many subsets at once, pass `within=True` to `rheon.gram.solve_subsets`.**

This recipe simulates a drifting noise feature (`slow`), an active within-week feature (`quick`, true slope `0.05`), and independent weekly level shifts in `y`:

```python
# Simulate 40 weeks: slow drifts with a 1-week half-life (zero true effect on y),
# y gets independent weekly level shifts, and only quick drives y inside each week (slope 0.05).
rng = np.random.default_rng(7)
n_weeks, per_week = 40, 504
n = n_weeks * per_week
slow = pl.Series(rng.standard_normal(n)).ewm_mean(half_life=per_week).to_numpy()
slow = slow / slow.std()
quick = rng.standard_normal(n)
level = 0.3 * rng.standard_normal(n_weeks)  # independent weekly shift in y
y = 0.05 * quick + level.repeat(per_week) + rng.standard_normal(n)

# Stamp rows from Monday onward and write Parquet.
start = datetime(2025, 1, 6)  # Monday start
ts = pl.datetime_range(start, start + timedelta(minutes=20 * (n - 1)), "20m", eager=True)
pl.DataFrame({"ts": ts, "slow": slow, "quick": quick, "y": y}).write_parquet("levels.parquet")

# Accumulate one unweighted Gram per week in a single pass.
lf = pl.scan_parquet("levels.parquet").with_columns(week=pl.col("ts").dt.truncate("1w"))
spec = rp.spec.ewridge(
    "blocks", targets=["y"], features=["slow", "quick"], group="week",
    half_life=float("inf"), solve_every=float("inf"),
)
bank = rp.ModelBank([spec])
bank.fit(lf)
level_blocks = bank.gram("blocks")

# Measure the chance correlation between the 40 weekly means of slow and y.
weekly = np.array([[g["means"][1], g["target_means"][0]] for g in level_blocks])  # weekly means of slow and y
print(f"the weekly means of slow and y correlate at {np.corrcoef(weekly.T)[0, 1]:.2f} over {n_weeks} weeks")

# 1 to 3. Compare union pooling vs. within-week pooling on slow and quick.
print(f"{'pooled':>12} {'slow':>7} {'t':>5} {'quick':>7} {'t':>5}")
for how, pooled in [("as a union", rp.gram.merge(level_blocks)), ("within weeks", rp.gram.merge(level_blocks, within=True))]:
    coef = rp.gram.solve(pooled)  # intercept coef[0] is nan when pooled within weeks
    t = rp.gram.coef_stats(pooled, coef)["t"]
    print(f"{how:>12} {coef[1]:>7.3f} {t[1]:>5.1f} {coef[2]:>7.3f} {t[2]:>5.1f}")

# Cross-check by fitting each week alone and computing the Fama-MacBeth t on slow.
each = rp.gram.solve_subsets(level_blocks, [[i] for i in range(n_weeks)])  # one fit per week
weekly_slow = np.array([fits[0]["coef"][1] for fits in each])
t_weeks = weekly_slow.mean() / (weekly_slow.std(ddof=1) / np.sqrt(n_weeks))  # Fama-MacBeth t
print(f"each week alone: slow's mean coefficient {weekly_slow.mean():.3f}, its t from the weeks {t_weeks:.1f}")
```

```text
the weekly means of slow and y correlate at -0.10 over 40 weeks
      pooled    slow     t   quick     t
  as a union  -0.025  -3.4   0.047   6.4
within weeks  -0.004  -0.3   0.046   6.5
each week alone: slow's mean coefficient 0.006, its t from the weeks 0.2
```

By chance, the 40 weekly means of `slow` and `y` correlate at `-0.10` (well inside `1/√40 ≈ 0.16`). Union pooling turns that noise into a spurious `-0.025` slope with `t = -3.4`. Within-week pooling removes it (`t = -0.3`), agreeing with per-week fits (`mean = 0.006`, `t = 0.2`), while both forms recover `quick` cleanly (`t = 6.4` and `6.5`).

## Key parameters

These settings control per-block Gram accumulation on `ewridge` and pooling behavior in `rheon.gram.merge`:

| parameter | default | effect |
|---|---|---|
| `group` | `None` | maintains one independent Gram per block key (such as truncated weeks) |
| `half_life` | required | set `float("inf")` for unweighted sums that pool directly; finite values require aging before pooling |
| `solve_every` | `0` (`inf` for `half_life=inf`) | set `float("inf")` to skip periodic online solves during accumulation |
| `target_gaps` | `"own_rows"` | `"pairwise"` keeps one shared Gram across all targets per block so blocks share identical `targets` |
| `gram_block_rows` | `0` | buffers rows into blocked matrix products (`256` runs 5.1× to 6.6× faster on wide feature sets; [Fit hundreds of features](fit-hundreds-of-features.md#add-rows-to-the-gram-in-blocks)) |
| `gram_threads` | `"auto"` | splits wide Gram updates across idle bank threads ([Run the Gram's work on idle threads](fit-hundreds-of-features.md#run-the-grams-work-on-idle-threads)) |
| `group_close` | `None` | `"monotone"` closes completed integer/text/categorical blocks so finished Grams flush to disk ([Read Grams from saved files](read-grams-from-saved-files.md)) |
| `within` (`rheon.gram.merge`) | `False` | `True` drops between-block mean differences and pools only within-block centered moments |

## Check that it worked

Verify that unit-weight pooled `weight_sum` equals total rows processed, pooled fits match direct least squares within `1e-12`, held-out Gram MSE matches raw rows, and aged decayed blocks match a single full-stream Gram within `1e-12`:

| what you see | what it means | what to do |
|---|---|---|
| `rheon.gram.merge` refuses blocks with differing `targets` | under `target_gaps="own_rows"`, each gap pattern creates a separate Gram per block | pool only Grams sharing the same `targets` list, or switch to `target_gaps="pairwise"` where valid |
| the pass runs out of memory | the bank holds a `k²` Gram for every open block | cast week keys to `.dt.date().cast(pl.Int32)`, set `group_close="monotone"`, and flush `bank.closed_groups()` per chunk ([Read Grams from saved files](read-grams-from-saved-files.md)) |
| `bank.coef()` disagrees with `rheon.gram.solve` | `solve_every=float("inf")` left `bank.coef()` frozen at the initial solve | solve directly from `bank.gram()` with `rheon.gram.solve` |
| pooled decayed blocks differ from one full-stream Gram | blocks were pooled with unaged weights relative to their own end times | age each block's weights to the stream end before merging ([Age decayed blocks before you pool them](#age-decayed-blocks-before-you-pool-them)) |
| union merge refuses a Gram | an input Gram was already pooled with `within=True` (zeroed means) | merge the raw blocks directly as a union instead of mixing within-pooled and raw Grams |
| intercept is `nan` | the Gram was pooled with `within=True`, so each block absorbed its own intercept | read the slopes, or use a union merge when you need a single intercept |
| a feature's t drops sharply under `within=True` | its union t came from co-movement of block levels | test level relationships by regressing weekly `target_means` on weekly `means` |
| `rheon.gram.solve_subsets` refuses a subset | the subset lists the same block index twice, which would double-count rows | include each block index at most once per subset |

When your question depends on non-quadratic losses, individual residuals, or robust sandwich standard errors rather than quadratic moments, run streaming specs with online diagnostics instead of Grams ([What a Gram cannot answer](../GRAM.md#what-a-gram-cannot-answer)).

## Next steps

Extend this workflow with these related guides:

- [Wide fits from Grams](../GRAM.md): complete mathematical reference and task table for every `rheon.gram` function.
- [Fit a ridge from a Gram](fit-a-ridge-from-a-gram.md): tune ridge grids, diagnose collinearity, and run converged Huber regression from one Gram.
- [Select columns that hold across the weeks](select-columns-stably-over-weeks.md): stability selection across week halves and per-block Fama–MacBeth slope checks.
- [Read Grams from saved files](read-grams-from-saved-files.md): flush closed weeks to Parquet, reload in NumPy, and export compact `float32` / `packed` Grams.
