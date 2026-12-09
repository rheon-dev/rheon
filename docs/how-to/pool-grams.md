<!-- kind: how-to -->
# Pool Grams

Combine disjoint per-block [Grams](../GLOSSARY.md#fitting-a-model) with `rheon.gram.merge` to fit and score holdout splits without re-reading rows. You can also age decayed blocks (`half_life < inf`) to a shared clock before pooling, or pool within blocks (`within=True`) to remove block-level mean shifts.

Start with [Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md) if you have not built per-block Grams yet. Once pooled, see [Fit a ridge from a Gram](fit-a-ridge-from-a-gram.md) for penalty grids and standard errors, or [Fit per-block coefficients](fit-per-block-coefficients.md) to check slope stability across blocks.

## Prerequisites

You need rheon with Polars and NumPy, plus disjoint per-block Grams:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`). Each recipe builds its own synthetic data.
- Per-block Grams from one pass of a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads), such as `ewridge` with `group="week"` via `pl.col("ts").dt.truncate("1w")`. Calling `bank.gram(name)` returns one dictionary per block ordered by group key, oldest first for weeks ([Keep weekly Grams of hundreds of features](fit-weekly-grams-in-one-pass.md#keep-weekly-grams-of-hundreds-of-features)).
- Disjoint row sets across blocks. `rheon.gram.merge` cannot detect overlap, so any row appearing in two blocks is double-counted.

[Pooling blocks](../GRAM.md#pooling-blocks) gives the Chan–Golub–LeVeque pairwise formula behind `rheon.gram.merge` and explains how within-block pooling removes block means. `rheon.gram.merge` pools weights at any scale (even below `1.5e-154` or above `1.3e154`), ignores zero-weight parts safely, and keeps `target_n_kish` accurate across extreme scales. In union mode (`within=False`), Python's `rheon.gram.merge` squares the pooled weight as `total**2` while Rust's `rheon.gram.solve_subsets` computes `total * total`. The two therefore agree to floating-point rounding (differing by at most 1 ULP in the spread term roughly once in 750 merges) rather than strictly to the bit.

## Pool blocks, and score a fit on blocks held out

Pool disjoint subsets of unweighted blocks (`half_life=float("inf")`) to fit on one span and evaluate mean squared error on held-out blocks without touching raw rows.

1. **Pool the fitting blocks with `rheon.gram.merge(blocks[:30])`** to obtain the Gram of all their rows.
2. **Fit coefficients with `rheon.gram.solve`,** returning the intercept followed by feature slopes.
3. **Pool the held-out blocks with `rheon.gram.merge(blocks[30:])`.**
4. **Score the fit directly on the held-out Gram** using `mean_squared_error`, reading only Gram arrays ([Every least-squares fit is a function of the Gram](../GRAM.md#every-least-squares-fit-is-a-function-of-the-gram)).

This recipe fits weeks 1–30, scores weeks 31–40 from their pooled Gram, and checks that score against the raw held-out rows:

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from rheon import polars as rp

# Generate 40 weeks (1 row every 20m) of 200 correlated features in 40 families of 5 (r = 0.5).
# Six features drive y; x25's true slope varies randomly each week around 0.15.
rng = np.random.default_rng(7)
n_weeks, per_week, k = 40, 504, 200
n = n_weeks * per_week
x = 0.7 * (rng.standard_normal((n, k)) + np.repeat(rng.standard_normal((n, k // 5)), 5, axis=1))
b25 = 0.15 + 0.3 * rng.standard_normal(n_weeks)
y = x[:, [0, 5, 10, 15, 20]] @ [0.5, 0.4, 0.3, 0.2, 0.1] + b25.repeat(per_week) * x[:, 25]
y += rng.standard_normal(n)
features = [f"x{j}" for j in range(k)]

# Write timestamped rows to Parquet so the pass scans lazily.
start = datetime(2025, 1, 6)  # Monday start
ts = pl.datetime_range(start, start + timedelta(minutes=20 * (n - 1)), "20m", eager=True)
pl.DataFrame({"ts": ts, **dict(zip(features, x.T)), "y": y}).write_parquet("weeks.parquet")

# Accumulate one unweighted Gram per week in a single blocked pass.
lf = pl.scan_parquet("weeks.parquet").with_columns(week=pl.col("ts").dt.truncate("1w"))
spec = rp.spec.ewridge(
    "blocks", targets=["y"], features=features, group="week",
    half_life=float("inf"), solve_every=float("inf"),
    gram_block_rows=256,      # combine 256 rows per matrix product for wide feature sets
)
bank = rp.ModelBank([spec])
bank.fit(lf)  # learn every row without building an output frame
blocks = bank.gram("blocks")  # one Gram dict per week, oldest first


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

The Gram-based held-out MSE matches the raw-row computation to every printed digit (1.1337 vs. 1.0912 in-sample). Reading `cross_centered` keeps `mean_squared_error` accurate even when feature means sit far from zero.

## Age decayed blocks before you pool them

**Under a finite half-life, age every block to the end of the pooled span before calling `rheon.gram.merge`.** Each block stores weights relative to its own final row. Pooling unaged blocks weights a week from a month ago as heavily as the latest week, overweighted by the decay elapsed since that block ended.

1. **Read each block's final clock from `bank.groups(name)["clock_last"]`,** which aligns with `gram()`'s block order.
2. **Compute each block's decay factor `0.5 ** (dt / half_life)`,** where `dt` is the capped clock distance from the block's last row to the stream's last row. When no clock step exceeds `gap_cap`, `dt` is simply the clock difference. Otherwise, sum `min(step, gap_cap)` across steps after the block's last row to match the model bank's capping.
3. **Scale `weight_sum` and `target_weights` by that decay factor.** Leave `means`, `comoments`, and `n_kish` untouched — weighted averages and Kish sizes are invariant to uniform weight scaling.
4. **Pool the aged copies with `rheon.gram.merge`.**

This recipe runs two 4-week half-life specs in one pass — one grouped by week and one ungrouped across the full stream — and checks unaged vs. aged pooling against the full-stream fit. Because every 20-minute step is below the 1-hour `gap_cap`, `dt` equals the plain timestamp difference:

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from rheon import polars as rp

# Generate 40 weeks of 200 correlated features and save to Parquet.
rng = np.random.default_rng(7)
n_weeks, per_week, k = 40, 504, 200
n = n_weeks * per_week
x = 0.7 * (rng.standard_normal((n, k)) + np.repeat(rng.standard_normal((n, k // 5)), 5, axis=1))
b25 = 0.15 + 0.3 * rng.standard_normal(n_weeks)
y = x[:, [0, 5, 10, 15, 20]] @ [0.5, 0.4, 0.3, 0.2, 0.1] + b25.repeat(per_week) * x[:, 25]
y += rng.standard_normal(n)
features = [f"x{j}" for j in range(k)]

# Stamp rows from Monday onward and write Parquet.
start = datetime(2025, 1, 6)  # Monday start
ts = pl.datetime_range(start, start + timedelta(minutes=20 * (n - 1)), "20m", eager=True)
pl.DataFrame({"ts": ts, **dict(zip(features, x.T)), "y": y}).write_parquet("weeks.parquet")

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
blocks, whole = bank.gram("by_week"), bank.gram("whole")[0]

# 1 to 3. Age each weekly block's weights to the final timestamp of the stream.
last = bank.groups("by_week")["clock_last"]  # final clock per week, aligned with blocks
aged = []
for block, end in zip(blocks, last):
    decay = 0.5 ** ((last.max() - end) / timedelta(weeks=4))  # 0.5 ** (dt / half_life)
    aged.append(
        dict(block, weight_sum=block["weight_sum"] * decay, target_weights=block["target_weights"] * decay)
    )

# 4. Compare unaged vs. aged weekly pooling against the single full-stream Gram.
for how, parts in [("as they are", blocks), ("aged", aged)]:
    gap = np.abs(rp.gram.solve(rp.gram.merge(parts)) - rp.gram.solve(whole)).max()
    shown = "below 1e-12" if gap < 1e-12 else f"{gap:.3f}"
    print(f"40 weeks pooled {how}: the largest gap from the whole stream's coefficients is {shown}")
```

```text
40 weeks pooled as they are: the largest gap from the whole stream's coefficients is 0.085
40 weeks pooled aged: the largest gap from the whole stream's coefficients is below 1e-12
```

Without aging, early weeks carry full weight and shift coefficients by up to 0.085. After aging each block's weights to the stream end, the pooled Gram matches the continuous full-stream fit within 1e-12.

## Pool within blocks to leave their levels out

**Pool with `within=True` to measure how features drive the target *inside* each block, without spurious correlation from drifting block levels.** In a union merge, chance correlation across 40 weekly means enters the co-moments while standard errors divide by every row as if every row confirmed it. If you actually want to test whether weekly *levels* co-move, run a 40-row regression of weekly `target_means` on weekly `means` instead.

1. **Pool with `rheon.gram.merge(blocks, within=True)`.** This averages each block's demeaned moments, producing the fixed-effects (within) estimator with an implicit intercept per block.
2. **Fit with `rheon.gram.solve`.** The intercept comes back `nan` because each block absorbed its own level — the same holds for every `rheon.gram` fitter on a within-pooled Gram.
3. **Compute standard errors with `rheon.gram.coef_stats`.** It uses `n − p − B` degrees of freedom, where `p` is the feature count and `B` is the count of non-empty blocks stored in `within_parts` (and per target in `target_within_parts`).
4. **For many subsets at once, pass `within=True` to `rheon.gram.solve_subsets`.**

This recipe simulates a drifting noise feature (`slow`), an active within-week feature (`quick`, true slope 0.05), and independent weekly level shifts in `y`:

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from rheon import polars as rp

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
blocks = bank.gram("blocks")

# Measure the chance correlation between the 40 weekly means of slow and y.
weekly = np.array([[g["means"][1], g["target_means"][0]] for g in blocks])  # weekly means of slow and y
print(f"the weekly means of slow and y correlate at {np.corrcoef(weekly.T)[0, 1]:.2f} over {n_weeks} weeks")

# 1 to 3. Compare union pooling vs. within-week pooling on slow and quick.
print(f"{'pooled':>12} {'slow':>7} {'t':>5} {'quick':>7} {'t':>5}")
for how, pooled in [("as a union", rp.gram.merge(blocks)), ("within weeks", rp.gram.merge(blocks, within=True))]:
    coef = rp.gram.solve(pooled)  # intercept coef[0] is nan when pooled within weeks
    t = rp.gram.coef_stats(pooled, coef)["t"]
    print(f"{how:>12} {coef[1]:>7.3f} {t[1]:>5.1f} {coef[2]:>7.3f} {t[2]:>5.1f}")

# Cross-check by fitting each week alone and computing the Fama-MacBeth t on slow.
each = rp.gram.solve_subsets(blocks, [[i] for i in range(n_weeks)])  # one fit per week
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

By chance, the 40 weekly means of `slow` and `y` correlate at −0.10 (well inside `1/√40 ≈ 0.16`). Union pooling turns that noise into a spurious −0.025 slope with `t = −3.4`. Within-week pooling eliminates it (`t = −0.3`), agreeing with per-week fits (`mean = 0.006`, `t = 0.2`), while both forms recover `quick` cleanly (`t = 6.4` and `6.5`).

## Check that it worked

**Verify that pooled fits and held-out Gram MSE match raw rows** (as checked in the first recipe) and that aged decayed blocks match a single full-stream Gram within `1e-12`.

| symptom | cause | fix |
|---|---|---|
| pooled decayed blocks differ from one full-stream Gram | blocks were pooled with unaged weights relative to their own end times | age each block's weights to the stream end before merging ([Age decayed blocks before you pool them](#age-decayed-blocks-before-you-pool-them)) |
| `rheon.gram.solve_subsets` refuses a subset | the subset lists the same block index twice, which would double-count rows | include each block index at most once per subset |
| union merge refuses a Gram | an input Gram was already pooled with `within=True` (zeroed means) | merge the raw blocks directly as a union instead of mixing within-pooled and raw Grams |
| intercept is `nan` | the Gram was pooled with `within=True`, so each block absorbed its own intercept | read the slopes, or use a union merge when you need a single intercept |
| a feature's t drops sharply under `within=True` | its union t came from co-movement of block levels | test level relationships on one row per block by regressing `target_means` on `means` |
