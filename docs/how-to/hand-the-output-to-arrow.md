<!-- kind: how-to -->
# Hand the output to Arrow

Export a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads)'s output to non-Polars consumers such as pyarrow or DuckDB through the Arrow PyCapsule interface.

Call `bank.fit_predict_arrow(df)` or `bank.predict_arrow(df)` instead of `fit_predict` or `predict` to receive one `ArrowStruct` per spec. Any library supporting `__arrow_c_array__` consumes an `ArrowStruct` directly with the exact same fields and values as `fit_predict`. This export interface is unstable and may change in a minor release ([What is stable](../VERSIONS.md#what-is-stable); [Which interfaces carry a promise](../explanation/polars-interfaces.md)).

## Prerequisites

Prepare rheon, sample frames, and an Arrow-compatible consumer:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The example reads `df` (400 rows on clock `t`) and `today` (the next 400 rows).
- A consumer that reads `__arrow_c_array__`, such as pyarrow, or one that takes a Polars `Series`, such as DuckDB ([Pass a struct to pyarrow or DuckDB](#pass-a-struct-to-pyarrow-or-duckdb)).

## Export the output as Arrow

**Consume each `ArrowStruct` exactly once.** Exporting transfers ownership of its Arrow buffers to the consumer, so reading the same `ArrowStruct` a second time raises `ValueError`.

1. **Fit and export with `bank.fit_predict_arrow(df)`,** which returns a list of one `ArrowStruct` per spec in spec order.
2. **Import each `ArrowStruct` once into your target library** (shown here with `pl.Series`) and reuse the resulting object.
3. **Serve new rows without learning** via `bank.predict_arrow(df)`.

This example exports one spec's output, verifies exact equality with `fit_predict`, demonstrates the single-read guard, and scores `today` (using `df` and `today` from [Example data](../EXAMPLE-DATA.md)):

```python
# Export one spec's output via Arrow PyCapsule and import it once as a Polars Series.
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0)
bank = rp.ModelBank([spec])
structs = bank.fit_predict_arrow(df)                    # returns one ArrowStruct per spec
ridge = pl.Series(structs[0])                           # any __arrow_c_array__ consumer reads this directly
print(f"{len(structs)} {type(structs[0]).__name__}; read as a Series: {ridge.name}, {ridge.len()} rows")
print(f"the same as fit_predict's column: {ridge.equals(rp.ModelBank([spec]).fit_predict(df)['ridge'])}")
# Attempting to export the same ArrowStruct twice raises ValueError.
try:
    pl.Series(structs[0])                               # second read fails because buffers were already handed off
except ValueError as e:
    print(e)
scored_structs = bank.predict_arrow(today)              # score new rows without learning
```

```text
1 ArrowStruct; read as a Series: ridge, 400 rows
the same as fit_predict's column: True
ArrowStruct.__arrow_c_array__(): this struct has already been exported, and the Arrow PyCapsule interface hands its buffers to the consumer, so it can be read once. Keep what the first read built, such as its pl.Series or pyarrow array, and read that.
```

## Key parameters

Choose the export method and Arrow consumer wrapper using these four entry points:

| option | when to set it | effect |
|---|---|---|
| `bank.fit_predict_arrow(df)` | fitting chunks in a Python loop | Learns the chunk in place and returns a list of one single-read `ArrowStruct` per spec in spec order. |
| `bank.predict_arrow(df)` | serving live batches without learning | Scores `df` without mutating bank state and returns one `ArrowStruct` per spec. |
| `pa.array(s)` / `pa.table(s)` | consuming output in pyarrow | Imports `ArrowStruct` directly through `__arrow_c_array__` with zero copies. |
| `pl.Series(s)` | passing output to DuckDB or Polars | Consumes `ArrowStruct` once into a Polars `Series` so engines expecting `__arrow_c_stream__` can read it. |

## Check the result

**Compare the imported Arrow array against `fit_predict`'s column.** In [Export the output as Arrow](#export-the-output-as-arrow), the `Series` read from `ArrowStruct` matches `fit_predict(df)["ridge"]` exactly, and a second export attempt raises `ValueError`.

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` saying the `ArrowStruct` has already been exported | PyCapsule transfers buffer ownership on the first read | import each `ArrowStruct` once (into `pa.array` or `pl.Series`) and reuse that object |
| DuckDB rejects a bare `ArrowStruct` | DuckDB expects `__arrow_c_stream__` rather than `__arrow_c_array__` | wrap the struct as `pl.Series(s)` before registering or querying it in DuckDB |
| exported fields belong to a different spec than expected | `fit_predict_arrow` returns structs in the bank's spec order | zip the returned list with `bank.specs` instead of assuming alphabetical order |

When staying inside Polars or writing Parquet directly, use `.rheon.fit_predict` ([Run a bank in a query](run-a-bank-in-a-query.md)) or `bank.fit_predict` ([Run a bank in a Python loop](run-a-bank-in-a-python-loop.md)) instead of this unstable Arrow export interface.

## Pass a struct to pyarrow or DuckDB

pyarrow reads an `ArrowStruct` directly, while DuckDB expects a Polars `Series` wrapper (verified on the library versions listed):

| consumer | tested version | how to pass `s` (`ArrowStruct`) |
|---|---|---|
| pyarrow | pyarrow 25.0.1 | pass directly to `pa.array(s)` or `pa.table(s)` with values and types unchanged |
| DuckDB | duckdb 1.5.5 | wrap as `pl.Series(s)`; DuckDB rejects a bare `ArrowStruct` because it looks for `__arrow_c_stream__`, and expands the output into one column per field |

## Next steps

Extend this workflow with related guides and references:

- [Feed a bank from a database](feed-a-bank-from-a-database.md) — stream SQL results into a bank via `pl.scan_arrow_c_stream`.
- [Run a bank in a Python loop](run-a-bank-in-a-python-loop.md) — drive chunks manually and inspect live `ModelBank` state.
- [Run a bank in a query](run-a-bank-in-a-query.md) — stream Parquet files lazily and write outputs straight to disk.
- [Which interfaces carry a promise](../explanation/polars-interfaces.md) — stability guarantees across Polars, Arrow, and command-line entry points.
