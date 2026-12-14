<!-- kind: tutorial -->
# Fit a model bank over parquet files in a query

Stream an online ridge regression over two million rows spread across eight Parquet files without loading the dataset into memory. You will build a lazy Polars [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) that streams rows through rheon, writes out-of-sample predictions directly to disk, and recovers the exact coefficients planted in the data.

To run the code, install rheon with Polars and NumPy via `pip install "rheon[polars,numpy]"`. Run all four steps in the same Python process inside a writable directory.

Four core terms appear throughout the steps:

- A **[spec](../GLOSSARY.md#the-model-bank-and-what-it-reads)** defines one model: its model family, input columns, and decay behavior.
- A **[model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads)** fits one model per spec together in a single pass over the rows.
- A **[stream](../GLOSSARY.md#the-model-bank-and-what-it-reads)** is the sequence of input rows in the order the bank reads them.
- A **[chunk](../GLOSSARY.md#the-model-bank-and-what-it-reads)** is one slice of the stream processed at a time (100,000 rows by default inside a query).

## 1. Write the stream to parquet files

Generate a synthetic stream with known ground truth and write it to eight Parquet files, one file at a time. The target `y` follows `1 + 2·x0 − x1` plus standard-normal noise scaled by 0.5, so the true coefficients are an intercept of 1, 2 on `x0`, and −1 on `x1`:

```python
from pathlib import Path

import numpy as np
import polars as pl

from rheon import polars as rp

# Write eight Parquet files of 250,000 rows each (2 million rows total).
Path("stream").mkdir(exist_ok=True)
rng = np.random.default_rng(0)
for part in range(8):
    x0, x1, noise = rng.standard_normal((3, 250_000))
    pl.DataFrame({
        "x0": x0,
        "x1": x1,
        "y": 1.0 + 2.0 * x0 - 1.0 * x1 + 0.5 * noise,   # true coefficients: 1, 2, -1; noise std 0.5
    }).write_parquet(f"stream/part-{part}.parquet")
print(sorted(p.name for p in Path("stream").glob("*.parquet")))
```

```text
['part-0.parquet', 'part-1.parquet', 'part-2.parquet', 'part-3.parquet', 'part-4.parquet', 'part-5.parquet', 'part-6.parquet', 'part-7.parquet']
```

## 2. Build the query

Define a lazy Polars query that scans all eight files and streams them through a model bank. `rheon.spec.ewridge` configures an exponentially weighted ridge regression, and `half_life=float("inf")` disables decay so every row carries equal weight. Chain `pl.scan_parquet`, `.rheon.fit_predict`, and `.rheon.unnest` to declare the pipeline. Building the query reads zero rows, yet its schema already lists every output column it will produce:

```python
spec = rp.spec.ewridge(
    "ridge",                                  # spec name (becomes the output column name)
    targets=["y"], features=["x0", "x1"],
    half_life=float("inf"),                   # equal weight on every row (no decay)
)
query = (
    pl.scan_parquet("stream/*.parquet")       # scan all eight files lazily without reading yet
    .rheon.fit_predict([spec])               # fit a new model bank in 100,000-row chunks
    .rheon.unnest([spec])                    # expand the "ridge" output into regular columns
)
print(query.collect_schema().names())
```

```text
['x0', 'x1', 'y', 'pred_y', 'resid_y', 'weight_sum', 'settled_frac', 'withheld_reason', 'coef_y_intercept', 'coef_y_x0', 'coef_y_x1', 'support_coef_y_intercept', 'support_coef_y_x0', 'support_coef_y_x1']
```

The query preserves the input columns (`x0`, `x1`, `y`) and appends one [output column](../GLOSSARY.md#what-a-bank-writes) named `ridge`. That column holds a Polars record of named [fields](../GLOSSARY.md#what-a-bank-writes), which `.rheon.unnest` unpacks into regular columns (expanding list fields `coef` and `support_coef` into one column per term):

| column | meaning |
|---|---|
| `pred_y` | prediction of `y` made strictly from prior rows |
| `resid_y` | residual `y` minus `pred_y` |
| `weight_sum` | total weight of prior rows backing the prediction (here, the prior row count) |
| `settled_frac` | null here because decay is disabled |
| `withheld_reason` | reason `pred_y` is null during warm-up, or null once ready |
| `coef_y_*` | fitted coefficients, emitted on the last row of each chunk and null elsewhere |
| `support_coef_y_*` | data share vs. ridge penalty (`ridge` or `ridge_factor`) for each slope on those same rows; null for the intercept |

See [OUTPUTS.md](../OUTPUTS.md#ewridge) for the full list of fields emitted by `ewridge`.

## 3. Run the query to a file

Execute the pipeline with `sink_parquet` to stream results directly to disk without holding two million rows in RAM. The bank reads one chunk at a time, predicts each row before learning from it, and passes the output chunk straight to the writer. Between chunks, the model keeps only its [Gram](../GLOSSARY.md#fitting-a-model) (the weight sum, column means, and centered co-moments), which stays fixed in size regardless of stream length:

```python
query.sink_parquet("fitted.parquet")           # execute lazily: scan, fit, and write chunk by chunk
print(pl.scan_parquet("fitted.parquet").select(pl.len()).collect().item(), "rows written")
```

```text
2000000 rows written
```

## 4. Read what it wrote

Scan the output file lazily to inspect the warm-up rows, verify the final coefficients, and check the residual spread against the planted noise:

```python
fitted = pl.scan_parquet("fitted.parquet")     # scan the output file lazily

# Inspect the first nine rows: early predictions are null until the warm-up gate opens.
first = fitted.head(9).select("y", "pred_y", "weight_sum", "withheld_reason").collect()
for y, pred, weight, reason in first.iter_rows():
    pred_text = "null" if pred is None else f"{pred:.2f}"
    print(f"y {y:5.2f}   pred_y {pred_text:>5}   weight_sum {weight:.0f}   withheld_reason {reason or 'null'}")

# Compare the final fitted coefficients against the planted values (1, 2, -1).
last = fitted.tail(1).collect().row(0, named=True)
print(f"intercept {last['coef_y_intercept']:.3f} (planted 1), x0 {last['coef_y_x0']:.3f} (planted 2), "
      f"x1 {last['coef_y_x1']:.3f} (planted -1)")

# Check the root mean square of out-of-sample residuals against the 0.5 noise std.
spread = fitted.select(pl.col("resid_y").pow(2).mean().sqrt()).collect().item()
print(f"residuals' root mean square {spread:.3f} (planted noise 0.5)")
```

```text
y  0.22   pred_y  null   weight_sum 0   withheld_reason above_max_error_inflation
y  1.26   pred_y  null   weight_sum 1   withheld_reason above_max_error_inflation
y  1.65   pred_y  null   weight_sum 2   withheld_reason above_max_error_inflation
y  2.75   pred_y  null   weight_sum 3   withheld_reason above_max_error_inflation
y  0.71   pred_y  null   weight_sum 4   withheld_reason above_max_error_inflation
y  0.51   pred_y  null   weight_sum 5   withheld_reason above_max_error_inflation
y  4.24   pred_y  null   weight_sum 6   withheld_reason above_max_error_inflation
y  3.03   pred_y  4.42   weight_sum 7   withheld_reason null
y -2.07   pred_y -1.60   weight_sum 8   withheld_reason null
intercept 1.000 (planted 1), x0 2.000 (planted 2), x1 -1.000 (planted -1)
residuals' root mean square 0.500 (planted noise 0.5)
```

On the first seven rows, the model has not learned enough rows to determine all three coefficients reliably: a fit of three coefficients on fewer than seven rows would more than double a new row's expected squared error over the noise. The `max_error_inflation` [gate](../GLOSSARY.md#warm-up-and-readiness) withholds `pred_y` and records `above_max_error_inflation` in `withheld_reason`. Starting on row 8, every row receives an [out-of-sample](../GLOSSARY.md#fitting-a-model) prediction made before the model learns that row. By the end of the stream, the estimated coefficients match the planted `1`, `2`, and `−1` to three decimal places, and the root-mean-square residual matches the 0.5 noise standard deviation.

## Where to go next

Apply this streaming pattern to your own workflow using the guide that matches your next task:

| goal | guide |
|---|---|
| fit an independent model per key (such as one per stock) | [Fit one model per group](../how-to/fit-one-model-per-group.md) |
| track drifting relationships along a timestamp clock | [Follow a local fit through a day](local-fit-with-a-clock.md) |
| save learned state and serve new rows in another process | [Fit, save and serve a model bank](fit-save-and-serve.md) |
| tune chunk size, filter outputs, or handle wide specs | [Run a bank in a query](../how-to/run-a-bank-in-a-query.md) |
| bound memory usage on large Parquet runs | [Bound a run's memory](../how-to/bound-memory.md) |
| understand why chunk boundaries never change numerical outputs | [Chunk invariance and streaming](../explanation/chunk-invariance-and-streaming.md) |
| learn why predictions and diagnostics stay out-of-sample | [Why every prediction is out-of-sample](../explanation/out-of-sample.md) |
| understand warm-up gates and withheld predictions | [Warm-up and readiness](../explanation/warm-up-and-readiness.md) |
