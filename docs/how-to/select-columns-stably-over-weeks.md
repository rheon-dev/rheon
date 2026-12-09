<!-- kind: how-to -->
# Select columns that hold across the weeks

Select features that survive resampling across weekly [Grams](../GLOSSARY.md#fitting-a-model) using stability selection (`rheon.gram.solve_subsets`). Calibrate the selection threshold empirically with sign-flip null runs (`target_signs`), and re-screen correlated columns independently inside every half and null draw (`jobs`).

Use this guide when a single lasso path ([Choose columns on a Gram's lasso path](choose-columns-on-the-lasso-path.md#choose-columns-on-a-grams-lasso-path)) picks unstable columns across samples. After selecting columns, check whether their slopes stay consistent week to week in [Fit per-block coefficients](fit-per-block-coefficients.md).

## Prerequisites

You need rheon with Polars and NumPy, plus one Gram per week:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`). The recipes build 40 weeks of 200 correlated features in 40 families of five (six active features).
- Weekly Grams from a single pass ([Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md)). Each half is a pooled Gram of 20 randomly drawn weeks out of 40.
- [Stability selection over halves of the weeks](../GRAM.md#stability-selection-over-halves-of-the-weeks) explains the Meinshausen–Bühlmann / Shah–Samworth error bound, whole-week subsampling, and sign-flip null runs.
- [Choose columns on a Gram's lasso path](choose-columns-on-the-lasso-path.md#choose-columns-on-a-grams-lasso-path) covers walking a single path on one Gram.

## Select the columns most halves choose

Stability selection runs the lasso path across many half-samples of weeks and retains features selected consistently.

1. **Accumulate one unweighted Gram per week** with `ewridge(..., group="week", half_life=float("inf"))`.
2. **Draw 50 complementary splits of the 40 weeks into pairs of 20-week halves** (100 halves total).
3. **Walk every half's lasso path up to eight active columns using `rheon.gram.solve_subsets(blocks, halves, path={"max_active": 8})`.** It ingests the Grams once, then merges and solves every half in Rust across the process's threads (`threads=` caps concurrency) without copying matrices per half in Python. A Python loop over `rheon.gram.merge` and `rheon.gram.lars_paths` produces matching paths (differing in union merges at most by last-bit rounding on `total**2` vs. `total * total`).
4. **Compute each column's selection frequency:** the fraction of halves where it was active at any knot along the path.
5. **Keep columns meeting a threshold `π_thr`** (such as 75%). With average half size `q` out of `p` columns, the expected false-selection count is bounded by `q² / ((2 π_thr − 1) p)` for `π_thr > 1/2` wherever [the bound's conditions](../GRAM.md#stability-selection-over-halves-of-the-weeks) hold.

Step 1 builds the 40-week Parquet dataset and collects one Gram per week:

```python
import time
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

# Stamp rows from Monday onward and write Parquet.
start = datetime(2025, 1, 6)  # Monday start
ts = pl.datetime_range(start, start + timedelta(minutes=20 * (n - 1)), "20m", eager=True)
pl.DataFrame({"ts": ts, **dict(zip(features, x.T)), "y": y}).write_parquet("weeks.parquet")

# 1. Stream once to accumulate one blocked Gram per week.
lf = pl.scan_parquet("weeks.parquet").with_columns(week=pl.col("ts").dt.truncate("1w"))
spec = rp.spec.ewridge(
    "blocks", targets=["y"], features=features, group="week",
    half_life=float("inf"), solve_every=float("inf"), target_gaps="pairwise", gram_block_rows=256,
)
bank = rp.ModelBank([spec])
bank.fit(lf)  # learn every row without building an output frame
blocks = bank.gram("blocks")  # one Gram dict per week, oldest first
```

Steps 2 through 5 run stability selection via Python merges plus `lars_paths`, then benchmark `rheon.gram.solve_subsets` doing the same work in one call:

```python
# 2. Draw 50 complementary splits of 40 weeks (100 halves of 20 weeks).
halves = []
splitter = np.random.default_rng(1)
for _ in range(50):
    order = splitter.permutation(n_weeks)
    halves += [sorted(order[:20]), sorted(order[20:])]

# 3. Merge each half in Python and walk its LARS path up to 8 active columns.
t0 = time.perf_counter()
merged = [rp.gram.merge([blocks[i] for i in half]) for half in halves]
paths = rp.gram.lars_paths(merged, max_active=8)  # one list per half, one path per target
seconds = time.perf_counter() - t0

# 4. Count how many halves activated each column at any knot.
chosen, sizes = np.zeros(k), []
for (path,) in paths:
    ever = set().union(*path["active"])  # union of active columns across all knots
    sizes.append(len(ever))
    chosen[[features.index(c) for c in ever]] += 1
freq = dict(zip(features, chosen / len(halves)))

# 5. Report planted frequencies, top noise features, and the theoretical false-selection bound.
planted = ["x0", "x5", "x10", "x15", "x20", "x25"]
print("planted: " + ", ".join(f"{c} {freq[c]:.2f}" for c in planted))
rest = sorted((f for f in features if f not in planted), key=lambda f: -freq[f])
print("the most chosen of the rest: " + ", ".join(f"{c} {freq[c]:.2f}" for c in rest[:4]))
q, threshold = np.mean(sizes), 0.75
print(f"chosen on at least {threshold:.0%} of the halves: {' '.join(f for f in features if freq[f] >= threshold)}")
print(f"{q:.1f} columns a half, so at most {q**2 / ((2 * threshold - 1) * k):.2f} false selections expected")

# Repeat step 3 with solve_subsets in one Rust call and verify identical selections.
t0 = time.perf_counter()
same = rp.gram.solve_subsets(blocks, halves, path={"max_active": 8})
agree = all(a[0]["active"] == b[0]["active"] for a, b in zip(same, paths))
print(f"solve_subsets chooses the same: {agree}")
print(f"time: {seconds:.2f} s by merge and lars_paths, {time.perf_counter() - t0:.2f} s by solve_subsets")
```

```text
planted: x0 1.00, x5 1.00, x10 1.00, x15 1.00, x20 1.00, x25 1.00
the most chosen of the rest: x4 0.45, x11 0.25, x86 0.20, x14 0.17
chosen on at least 75% of the halves: x0 x5 x10 x15 x20 x25
8.0 columns a half, so at most 0.64 false selections expected
solve_subsets chooses the same: True
time: 0.19 s by merge and lars_paths, 0.01 s by solve_subsets
```

All six planted columns are chosen on 100% of halves, making them the exact stable set at 75%. The highest-frequency noise feature (`x4`, 45%) shares `x0`'s correlated family and often fills one of the two remaining places in an eight-column path. With `q = 8.0`, the bound predicts at most 0.64 false selections on average, and this run selects zero. `solve_subsets` matches every path in 0.01 s versus 0.19 s for the Python loop (measured on 14 cores at a 1-minute load average near 14).

Look closely at `x25`: it hits 1.00 even though its slope changes every week. To test whether a selected slope actually holds from week to week, see [Fit per-block coefficients](fit-per-block-coefficients.md).

## Set the threshold from null runs, by sign flips

Use sign-flip null runs when correlated feature families or fixed path stops (`max_active=8`) can push noise features past the theoretical bound. Each null run assigns random `±1` signs to weeks, negating those weeks' targets so no column keeps a consistent sign across weeks, and re-runs every half.

1. **Draw a `(n_weeks, 100)` matrix of `±1` signs** for 100 null runs.
2. **Run real and null selections pooled within weeks** via `rheon.gram.solve_subsets(..., within=True)` and `target_signs=signs`. `solve_subsets` requires `within=True` beside `target_signs`, because negating a week's target mean in a union merge would distort between-week mean gaps.
3. **Record the maximum selection frequency in each null run** and take their 95th percentile as the empirical threshold. Only 5% of null runs produce any feature above it.
4. **Retain features whose real selection frequency exceeds that threshold.**

Continuing directly from [Select the columns most halves choose](#select-the-columns-most-halves-choose) (reusing `blocks`, `halves`, and `planted`):

```python
# Compute per-column selection frequencies for the real run and each null draw.
def frequencies(run):
    """The share of the halves that chose each column: active at any knot of its path."""
    chosen = np.zeros(k)
    for (path,) in run:
        chosen[[features.index(c) for c in set().union(*path["active"])]] += 1
    return chosen / len(run)


# 1 and 2. Run real stability selection and 100 weekly sign-flip null draws within weeks.
signs = np.random.default_rng(2).choice([-1.0, 1.0], size=(n_weeks, 100))  # +/-1 per week, 100 null draws
real = rp.gram.solve_subsets(blocks, halves, path={"max_active": 8}, within=True)
null = rp.gram.solve_subsets(blocks, halves, path={"max_active": 8}, within=True, target_signs=signs)

# 3. Compute real frequencies and the 95th-percentile threshold across all 100 null draws.
freq = dict(zip(features, frequencies(real)))
null_max = np.array([frequencies(run).max() for run in null])  # peak frequency per null draw
threshold = np.quantile(null_max, 0.95)

# 4. Print planted columns, top noise columns, and the features clearing the calibrated threshold.
print("planted: " + ", ".join(f"{c} {freq[c]:.2f}" for c in planted))
rest = sorted((f for f in features if f not in planted), key=lambda f: -freq[f])
print("the most chosen of the rest: " + ", ".join(f"{c} {freq[c]:.2f}" for c in rest[:4]))
print(f"the most chosen column of a null run: {np.median(null_max):.2f} of the halves at the median draw, {threshold:.2f} at the 95th percentile")
print(f"null runs in which a column is chosen on at least 75% of the halves: {(null_max >= 0.75).sum()} of {len(null)}")
print(f"chosen on more halves than {threshold:.2f}: {' '.join(f for f in features if freq[f] > threshold)}")
```

```text
planted: x0 1.00, x5 1.00, x10 1.00, x15 1.00, x20 1.00, x25 1.00
the most chosen of the rest: x4 0.49, x11 0.25, x86 0.20, x14 0.16
the most chosen column of a null run: 0.81 of the halves at the median draw, 0.95 at the 95th percentile
null runs in which a column is chosen on at least 75% of the halves: 76 of 100
chosen on more halves than 0.95: x0 x5 x10 x15 x20 x25
```

Even under random weekly sign flips, the top column in a null run reaches 0.81 at the median draw. Every half must pick eight columns, so strong week-specific effects still enter after sign flipping, pushing 76 of 100 null runs past 0.75. The calibrated 95th percentile (0.95) cleanly separates the six planted features from the top noise feature (`x4` at 0.49).

Both `solve_subsets` calls together (the real run plus 100 null runs across 100 halves at 200 columns) ran in 0.13 s. An equivalent Python loop calling `merge` and `lars_paths` took 18 s (0.17 s per draw). Timings are the best of three runs on an M4 Pro on 2026-11-08 (two threads, 14 cores, load average near 7).

## Screen the columns again for each half and each null run

When a wide pipeline pre-screens columns by target correlation before running the lasso path, re-screen inside every half and every null draw. Screening once on the real target leaks target signs into null runs and biases subsamples.

1. **Compute each `(half, draw)` screen from per-week moment vectors** — for instance, the 40 columns with the largest within-week absolute correlation. Reading only weekly vectors avoids merging any matrix during screening.
2. **Build one job dict per `(half, draw)`** containing `"subset"`, `"target"`, `"draw"`, and `"features"`.
3. **Execute every job in one call with `rheon.gram.solve_subsets(..., jobs=jobs)`.** It merges each half's co-moments once over the union of columns its jobs touch, re-pools cross-moments once per draw, and returns one path per job in order. Under `within=True`, each job's path matches `rheon.gram.lars_path` on `rheon.gram.subset(rheon.gram.merge(half_grams, within=True), ["intercept", *features])` with signed cross-moments to the bit.
4. **Calibrate the threshold from null draws** as in [Set the threshold from null runs, by sign flips](#set-the-threshold-from-null-runs-by-sign-flips), then filter the real draw (`draw = 0`).

Continuing from [Select the columns most halves choose](#select-the-columns-most-halves-choose) (reusing `blocks`, `halves`, and `planted`), this runs draw 0 as the real target alongside 20 null draws:

```python
# Build 21 sign vectors: draw 0 is the real target (+1), draws 1..20 are random +/-1 sign flips.
signs = np.random.default_rng(2).choice([-1.0, 1.0], size=(n_weeks, 21))
signs[:, 0] = 1.0

# 1. Extract weekly weights, centered cross-moments, and feature variances for fast vector screening.
w = np.array([b["target_weights"][0] for b in blocks])  # weekly target weights
c = np.stack([b["cross_centered"][0][1:] for b in blocks])  # weekly feature-target cross-moments
v = np.stack([np.diag(b["comoments"])[1:] for b in blocks])  # weekly feature variances

# 2. Screen the top 40 correlated columns independently for every (half, draw) pair.
jobs = []
for s, half in enumerate(halves):
    for d in range(signs.shape[1]):
        cov = (w[half] * signs[half, d]) @ c[half] / w[half].sum()
        var = w[half] @ v[half] / w[half].sum()
        screen = np.argsort(-np.abs(cov) / np.sqrt(var))[:40]
        jobs.append({"subset": s, "draw": d, "target": "y", "features": [features[j] for j in screen]})

# 3. Run all 2,100 screened LARS paths in one Rust call (one returned path per job).
runs = rp.gram.solve_subsets(
    blocks, halves, path={"max_active": 8}, within=True, target_signs=signs, jobs=jobs
)

# 4. Tally per-draw selection frequencies and compute the 95th-percentile null cutoff.
chosen = np.zeros((signs.shape[1], k))
for job, path in zip(jobs, runs):
    chosen[job["draw"], [features.index(c) for c in set().union(*path["active"])]] += 1
freq = chosen / len(halves)
null_max = freq[1:].max(axis=1)  # peak selection frequency per null draw
threshold = np.quantile(null_max, 0.95)
real = dict(zip(features, freq[0]))

# Print screen counts, planted frequencies, null quantiles, and features clearing the cutoff.
screens = {frozenset(job["features"]) for job in jobs}
print(f"{len(jobs)} paths, each on 40 of the {k} columns, {len(screens)} screens among them")
print("planted: " + ", ".join(f"{c} {real[c]:.2f}" for c in planted))
print(f"the most chosen column of a null run: {np.median(null_max):.2f} of the halves at the median draw, {threshold:.2f} at the 95th percentile")
print(f"chosen on more halves than {threshold:.2f}: {' '.join(f for f in features if real[f] > threshold)}")
```

```text
2100 paths, each on 40 of the 200 columns, 2100 screens among them
planted: x0 1.00, x5 1.00, x10 1.00, x15 1.00, x20 1.00, x25 1.00
the most chosen column of a null run: 0.81 of the halves at the median draw, 0.95 at the 95th percentile
chosen on more halves than 0.95: x0 x5 x10 x15 x20 x25
```

All 2,100 paths ran on distinct 40-column screens. Every planted column passes every screen and reaches 1.00, while null runs again place the 95th-percentile threshold at 0.95 so only the six planted features survive.

Benchmarked on an M4 Pro on 2026-11-08 (load average near 5, best of three runs) across 100 halves of 19 out of 38 Grams, 11 draws, and 10 targets. Each of the 11,000 paths screened 400 of 1,500 columns, taking 13 ms per half via `solve_subsets(..., jobs=...)` versus 700 ms per half for a Python `merge` + `subset` + `lars_path` loop.

## Check the result

**Verify that retained columns clear a null-calibrated threshold produced under the exact same screening step used on the real data.**

| symptom | cause | fix |
|---|---|---|
| noise column selected on most halves | shares a correlated family with an active column and enters remaining path places | calibrate the threshold empirically with sign-flip null runs ([Set the threshold from null runs, by sign flips](#set-the-threshold-from-null-runs-by-sign-flips)) |
| `target_signs` is refused | union pooling was requested without `within=True` | add `within=True` |
| selected feature's slope flips sign across weeks | stability selection bounds false selections, not slope constancy | test week-to-week slope stability ([Fit per-block coefficients](fit-per-block-coefficients.md)) |
