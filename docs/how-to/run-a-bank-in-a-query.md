<!-- kind: how-to -->
# Run a bank in a query

Stream a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) inside a lazy Polars [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) with [`lf.rheon.fit_predict(specs)`](https://rheon-dev.github.io/rheon/namespaces.html#rheon.polars._frame.LazyFrameRheonNamespace.fit_predict) to write outputs straight to disk, filter rows without inflating memory, and catch column mistakes before reading a row.

When the query runs, Polars streams rows through the bank in chunks of `chunk_size` rows (`100,000` by default). You can also run the same bank [in a Python loop](run-a-bank-in-a-python-loop.md), [from the command line](run-a-bank-from-the-command-line.md), or [export its output to Arrow](hand-the-output-to-arrow.md).

## Prerequisites

Make sure the library, input files, and specs are ready before building the query:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. These examples read `ticks.parquet` and the same 400 rows split across `ticks/*.parquet` on clock `t`, cycling through stocks `b0` to `b3` in `stock_id`. Planted `y` is `1 + 2·x0 − x1` plus noise with zero loading on `x2`; `lf` scans `ticks.parquet`, and `later` scans the next 400 rows.
- One or more [specs](../GLOSSARY.md#the-model-bank-and-what-it-reads) describing the models to fit.

## Run the query to a file

Build one lazy chain from Parquet scan through the model bank to the output file, then execute it once.

1. **Scan the input files lazily with `pl.scan_parquet`.** No rows are read until you execute the query.
2. **Attach the bank with `.rheon.fit_predict(specs, chunk_size=...)`.** Choosing `chunk_size` trades memory against per-chunk overhead without changing predictions ([Set the chunk size](set-the-chunk-size.md); [Chunk invariance and streaming](../explanation/chunk-invariance-and-streaming.md)). You can also pass `threads=` to size the bank's thread pool ([Use more cores](use-more-cores.md)) and `max_total_bytes=` to cap total state memory across groups ([Bound a run's memory](bound-memory.md)). Memory scales with model state and a few chunks in flight, never with total file length.
3. **Add post-bank Polars steps.** Chaining `filter`, `select`, or `head(5)` after `.rheon.fit_predict` transforms only the output; `head(5)` stops the bank after five rows, and `select` lets Polars skip unused input columns. Keep `filter` and computed columns after the bank to avoid Polars read-ahead spikes ([Put filters and computed columns after the bank](bound-memory.md#put-filters-and-computed-columns-after-the-bank)).
4. **Execute the query.** Use `sink_parquet()` to stream output straight to disk, `collect()` to materialize one frame in memory, or `collect_batches()` to consume one chunk at a time.

This example streams a two-ridge spec over `ticks/*.parquet` in 100,000-row chunks, compares it against one-row chunks over `ticks.parquet`, and inspects stock `b3`'s final coefficients (using `ticks.parquet` and `ticks/*.parquet` from [Example data](../EXAMPLE-DATA.md)):

```python
spec = rp.spec.ewridge(                                   # per-stock ridge regression over two ridge penalties
    "ridge",
    targets=["y"], features=["x0", "x1", "x2"],
    clock="t", half_life=600.0, gap_cap=300.0,
    group="stock_id", ridge=[1e-6, 0.1], standardize=True,
)
# Stream ticks/*.parquet through the bank, filter after warm-up, and write to disk.
(
    pl.scan_parquet("ticks/*.parquet")                    # scan input files lazily
    .rheon.fit_predict([spec], chunk_size=100_000)       # fit in 100,000-row chunks from an empty bank
    .filter(pl.col("ridge").struct.field("weight_sum") > 50)   # filter output rows only; bank still learns every row
    .select("t", "stock_id", "ridge")                     # read only these columns plus the spec's inputs
    .sink_parquet("fitted.parquet")                       # execute lazily without holding the full output in RAM
)
fitted = pl.read_parquet("fitted.parquet")
print(f"{fitted.height} rows past the filter; the record's fields: {fitted['ridge'].struct.fields}")

# Re-run the same spec one row per chunk to verify chunk invariance.
one_row_chunks = pl.scan_parquet("ticks.parquet").rheon.fit_predict([spec], chunk_size=1).collect()
same = one_row_chunks.filter(pl.col("ridge").struct.field("weight_sum") > 50)["ridge"].struct.field("pred_y__r0.1")
print(f"largest difference, chunks of 100,000 against chunks of 1: {(fitted['ridge'].struct.field('pred_y__r0.1') - same).abs().max()}")

# Inspect stock b3's final coefficients for the first ridge penalty.
last = fitted.filter(pl.col("stock_id") == "b3").row(-1, named=True)
intercept, b0, b1, b2 = last["ridge"]["coef"][:4]        # [intercept, x0, x1, x2] for ridge=1e-6
print(f"b3's coefficients on its last row: intercept {intercept:.2f}, x0 {b0:.2f}, x1 {b1:.2f}, x2 {b2:.2f}")
```

```text
172 rows past the filter; the record's fields: ['pred_y__r0.000001', 'resid_y__r0.000001', 'pred_y__r0.1', 'resid_y__r0.1', 'weight_sum', 'settled_frac', 'withheld_reason', 'coef', 'support_coef']
largest difference, chunks of 100,000 against chunks of 1: 0.0
b3's coefficients on its last row: intercept 1.04, x0 1.99, x1 -0.97, x2 -0.13
```

The bank appends one output column named `"ridge"` whose value on each row is a record of named fields ([Find an output field](find-an-output-field.md)). Filtering on `weight_sum > 50` keeps each stock's rows once roughly 50 rows of decayed weight back its fit.

## Unnest a wide spec before writing it

**Unnest wide spec outputs before `sink_parquet` to speed up Parquet writes.** Polars encodes nested record fields several times slower than flat columns, which adds up on wide specs such as a 20-series `ew_cov` emitting 233 fields.

1. **Chain `.rheon.unnest([spec])` after `.rheon.fit_predict`** to expand each field into its own top-level column.
2. **Write the flattened stream to disk** with `.rheon.unnest([spec]).sink_parquet("fitted.parquet")`.

On the command line, `--output-layout flat` produces the same flat layout ([RUNNER.md](../RUNNER.md)).

## Filter after the bank

**Place every `filter` after `.rheon.fit_predict`, never before it.** A post-bank filter keeps streaming memory flat. Placing a `filter` before the bank causes Polars to buffer several blocks of each Parquet file per thread. On a 12M-row benchmark measured on 2026-09-02, peak resident memory reached `2.53 GB` with the filter before the bank versus `0.78 GB` after it ([How the numbers are made](../PERFORMANCE.md#how-the-numbers-are-made)).

To exclude rows from learning while still predicting them, pass weight `0` instead of filtering them out ([Hold a row back](hold-a-row-back.md#keep-a-model-from-learning-rows-in-a-query)).

## Catch a misnamed column before the query runs

**`lf.rheon.fit_predict` validates every spec's columns against the input schema when you build the query, before reading any rows.** A missing column raises `rheon.ColumnNotFoundError` (a `ValueError` and Polars' `ColumnNotFoundError`), and a wrong column dtype such as text for a feature raises `rheon.WrongTypeError` (a `TypeError`). Value-level problems — such as a null clock or backward clock step — are caught while the query executes. They arrive as `polars.exceptions.ComputeError` under py-polars 1.x or directly as `ValueError` under 2.0, naming the offending row and fix.

1. **Wrap `.rheon.fit_predict(...)` in a `try` block** when constructing the query.
2. **Catch `ValueError` (or `TypeError` for dtype mismatches)** and read the column name reported in the error message.

This example uses `ticks.parquet` from [Example data](../EXAMPLE-DATA.md):

```python
misspelled = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x9"], half_life=100.0)
try:
    pl.scan_parquet("ticks.parquet").rheon.fit_predict([misspelled])   # validated against schema immediately
except ValueError as e:
    print(e)
```

```text
spec "ridge": feature column "x9" is not in the input, whose columns are ["t", "ts", "x0", "x1", "x2", "signal_a", "signal_b", "y", "ret", "stock_id", "group", "session", "venue"]. Name a column the input has, or add it to the input.
```

## Call the functions a type checker sees

**Use `rp.fit_predict`, [`rp.predict`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.predict), and [`rp.unnest`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.unnest) when running static type checkers.** Because importing `rheon.polars` registers the `.rheon` namespace dynamically on Polars frames, static checkers like mypy and pyright cannot resolve `.rheon` methods.

1. **Replace each `.rheon.<method>` call with `rp.<method>`.**
2. **Pass the query or frame as the first argument.**

This example uses `lf` and `later` from [Example data](../EXAMPLE-DATA.md):

```python
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0)
fitted = rp.fit_predict(lf, [spec], save_state="ridge.state")   # equivalent to lf.rheon.fit_predict(...)
columns = rp.unnest(fitted, [spec]).collect()                   # equivalent to fitted.rheon.unnest([spec]); saves state
predicted = rp.predict(later, "ridge.state").collect()             # equivalent to later.rheon.predict("ridge.state")
```

## Key parameters

Control streaming chunk size, parallelism, memory bounds, and state files on `.rheon.fit_predict` and `rp.fit_predict` with these six parameters:

| parameter | default | effect |
|---|---|---|
| `specs` | `None` | List of specs to run; may be omitted when `load_state` supplies saved specs. |
| `chunk_size` | `None` (`100,000`) | Rows processed per streaming chunk; changes memory and throughput without altering outputs. |
| `threads` | `None` (shared pool) | Caps the bank's worker threads for this query. |
| `max_total_bytes` | `None` | Hard cap on open-group bank state bytes; default `None` warns at 512 MiB and 1 GiB without refusing chunks. |
| `load_state` / `save_state` | `None` | Resumes from an existing state file and writes final state to disk once the query finishes. |
| `closed_groups` | `None` | Destination Parquet path for draining `group_close` rows after every chunk. |

## Check the result

**Verify bit-for-bit chunk invariance and compare estimated coefficients against the planted truth.** In the output of [Run the query to a file](#run-the-query-to-a-file), chunks of 100,000 rows and chunks of 1 row differ by `0.0`. Stock `b3`'s final coefficients sit close to the planted intercept `1`, slopes `2` on `x0` and `−1` on `x1`, and `0` on `x2`.

| what you see | what it means | what to do |
|---|---|---|
| `ColumnNotFoundError` or `WrongTypeError` when building the query | a spec named a missing column or incompatible dtype | fix the column name or cast its dtype before `.rheon.fit_predict` |
| `ComputeError` or `ValueError` mid-run | a row value violated a clock or numeric contract (null clock, step back, or negative count) | inspect the named row and fix ordering or sentinels upstream |
| peak RAM spikes during `sink_parquet` | a `filter` or computed column ran before `.rheon.fit_predict`, increasing Polars read-ahead | move `filter` after `.rheon.fit_predict` or pass weight `0` |
| slow Parquet writes on wide specs | Polars encodes wide nested output columns slower than flat columns | chain `.rheon.unnest([spec])` right before `sink_parquet` |
| mypy or pyright flags `.rheon` as unknown | the `.rheon` frame namespace registers dynamically at import time | call top-level `rp.fit_predict`, `rp.predict`, and `rp.unnest` instead |

When you need live inspection between chunks (`bank.coef()`, `bank.summary()`, or `bank.check()`), run the bank in [Run a bank in a Python loop](run-a-bank-in-a-python-loop.md); for scheduled batch jobs without Python, see [Run a bank from the command line](run-a-bank-from-the-command-line.md).

## Next steps

Extend this workflow with related guides and references:

- [Set the chunk size](set-the-chunk-size.md) — balance streaming RAM against throughput and understand `coef` emission per chunk.
- [Bound a run's memory](bound-memory.md) — cap bank state and prevent Polars Parquet read-ahead spikes.
- [Run a bank in a Python loop](run-a-bank-in-a-python-loop.md) — inspect, check, or save a live `ModelBank` between chunks.
- [Chunk invariance and streaming](../explanation/chunk-invariance-and-streaming.md) — why predictions match across every `chunk_size`.
