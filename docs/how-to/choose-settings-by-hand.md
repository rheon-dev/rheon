<!-- kind: how-to -->
# Choose settings by hand

Select one winning grid point manually from an in-memory [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) output using `rp.eval.metrics`, reproducing a single-split `rp.eval.grid_search(..., n_splits=1)`. For bounded-memory selection over large files, use `rp.eval.grid_search` directly ([CALIBRATION.md](../CALIBRATION.md)). To switch grid points automatically on every row, see [Choose among a grid's settings as the stream runs](choose-among-a-grid-online.md).

## Prerequisites

Prepare the following before running a manual split:

- rheon, Polars, and NumPy installed (the script writes its own synthetic Parquet file).
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) carrying a [grid](../GLOSSARY.md#grids), such as a list of `half_life` values. See [Choose a model's settings from the stream's own errors](../CALIBRATION.md) for the streaming single-call equivalent and why selections must be evaluated on unseen rows.

## Choose on one half, and report on the other

Use a manual split when you already have the collected output frame in memory, or when you need a custom metric outside `rp.eval.grid_search`. While `rp.eval.grid_search` streams in bounded memory by keeping only a few sums per slot and fold, scoring manually with `rp.eval.metrics` holds the entire output frame in RAM.

1. **Collect the query output into memory** via `out = lf.rheon.fit_predict([spec]).collect()`, storing one prediction per row and [slot](../GLOSSARY.md#grids).
2. **Split the frame into matching halves** with `out.head(out.height - out.height // 2)` and `out.tail(out.height // 2)`. Those are the exact selection and evaluation halves used by `rp.eval.grid_search(..., n_splits=1)`.
3. **Score each half with `rp.eval.metrics(half, spec)`**, producing one row per slot with its `mse`.
4. **Pick the slot with the lowest MSE on the first half.**
5. **Report that slot's MSE on the second half**, which played no part in choosing it.

Run the manual split on a five-point half-life grid and verify exact agreement with `rp.eval.grid_search(..., n_splits=1)`:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate y = b * x0 + 0.5 * x1 + unit noise with b following a slow random walk.
rng = np.random.default_rng(9)
n = 40_000
x0, x1, e = rng.standard_normal((3, n))
b = 1.0 + np.cumsum(rng.normal(0, 0.01, n))
pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": b * x0 + 0.5 * x1 + e}).write_parquet("wander.parquet")
grid = rp.spec.ewridge(
    "grid", targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0,
    half_life=[25.0, 100.0, 400.0, 1_600.0, 6_400.0],
)
lf = pl.scan_parquet("wander.parquet")

# 1. Execute the query and hold the output frame in memory.
out = lf.rheon.fit_predict([grid]).collect()
# 2 and 3. Split into first and second halves and score every slot on each half.
first = rp.eval.metrics(out.head(out.height - out.height // 2), grid)
second = rp.eval.metrics(out.tail(out.height // 2), grid)
# 4. Select the lowest-MSE slot on the first half.
pick = first.sort("mse")["slot"][0]
# 5. Evaluate that chosen slot on the held-out second half.
print(f"by hand: {pick}, mse {second.filter(slot=pick)['mse'].item():.4f} on the second half")

# Verify identical slot and held-out MSE against streaming grid_search(n_splits=1).
table = rp.eval.grid_search(lf, grid, n_splits=1)
chosen = table.filter(pl.col("folds_chosen") == 1)["slot"].item()
print(f"grid_search: {chosen}, mse {table.filter(kind='choice')['mse'].item():.4f} on the second half")
```

```text
by hand: pred_y@h100, mse 1.0287 on the second half
grid_search: pred_y@h100, mse 1.0287 on the second half
```

## Check that it worked

Your manual split matches `rp.eval.grid_search(..., n_splits=1)` when both pick the exact same slot at the exact same held-out MSE:

| what you see | what it means | what to do |
|---|---|---|
| same slot, slightly different MSE | one slot warms up later: `rp.eval.metrics` scores each slot on its own non-null rows, whereas `rp.eval.grid_search` scores only rows where every slot is ready | filter `out` to rows where all slots are non-null before calling `rp.eval.metrics`, or use `rp.eval.grid_search` |
| different slot chosen | top slots nearly tie, or they were evaluated on slightly different warm-up rows | inspect both slots' errors and report the deployed slot's MSE on the held-out half |
