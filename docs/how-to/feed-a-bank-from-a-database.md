<!-- kind: how-to -->
# Feed a bank from a database

Stream SQL query results from DuckDB or an ADBC driver directly into a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) via `pl.scan_arrow_c_stream`, without staging intermediate files on disk.

## Prerequisites

Prepare rheon, a recent Polars release, and your database driver:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The example queries `ticks.parquet`.
- py-polars 1.43.0 or newer, which provides `pl.scan_arrow_c_stream`.
- DuckDB or an ADBC driver installed separately (rheon depends on neither).

## Read an SQL statement's result into a bank

Because a model bank expects rows in [clock](../GLOSSARY.md#time) order, let the database sort the result and hand the Arrow stream straight to Polars. Data moves across the Arrow PyCapsule interface, so pyarrow is not required.

1. **Order rows by the clock column** with `ORDER BY` in your SQL statement.
2. **Execute the query on a dedicated cursor** created via `con.cursor()`.
3. **Wrap the result in `pl.scan_arrow_c_stream`** to create a lazy Polars [query](../GLOSSARY.md#the-model-bank-and-what-it-reads).
4. **Chain `.rheon.fit_predict(specs)`** onto that query.
5. **Run the query** with `collect()` (or `sink_parquet()` to stream straight to disk).

This example queries `ticks.parquet` from [Example data](../EXAMPLE-DATA.md) through DuckDB:

```python
import duckdb

spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", gap_cap=300.0,
                       half_life=100.0)
con = duckdb.connect()                                    # in-memory DuckDB connection
sql = "SELECT * FROM 'ticks.parquet' ORDER BY t"          # sort rows in clock order inside SQL
fitted = (
    pl.scan_arrow_c_stream(con.cursor().sql(sql))         # stream from a dedicated cursor
    .rheon.fit_predict([spec])
    .collect()
)
# With ADBC on a dedicated cursor: cur.execute(sql), then pl.scan_arrow_c_stream(cur.fetch_arrow())
```

## Key parameters

Control SQL ordering, cursor isolation, and Polars streaming behavior across database-backed bank runs with these five options:

| option | when to set it | effect |
|---|---|---|
| `ORDER BY <clock>` (SQL) | any clocked spec | Sorts rows inside the database before streaming so every group arrives in clock order without buffering in Polars. |
| `con.cursor()` (DuckDB / ADBC) | every open stream | Gives each active Arrow C stream its own cursor so concurrent statements never truncate or scramble rows. |
| `chunk_size` (`fit_predict`) | memory or throughput tuning (default `100,000`) | Caps how many streamed Arrow rows enter the bank per chunk without changing outputs. |
| `save_state` (`fit_predict`) | scheduled or resumed pipelines (default `None`) | Persists final bank state to disk once the database stream completes. |
| `sink_parquet()` (Polars) | outputs larger than RAM | Streams predictions straight to Parquet instead of materializing every row with `collect()`. |

## Check the result

**Compare database-streamed predictions against fitting directly from the Parquet file.** This check uses `spec` and `fitted` from [Read an SQL statement's result into a bank](#read-an-sql-statements-result-into-a-bank):

```python
direct = pl.scan_parquet("ticks.parquet").rheon.fit_predict([spec]).collect()   # direct Parquet reference
print("the same predictions as the file's:",
      fitted["ridge"].struct.field("pred_y").equals(direct["ridge"].struct.field("pred_y")))
```

```text
the same predictions as the file's: True
```

**Verify cursor isolation against live databases with the bundled scripts.** [examples/duckdb_cursors.py](../../examples/duckdb_cursors.py) and [examples/adbc_cursors.py](../../examples/adbc_cursors.py) exercise the cursor rules from [Give every SQL statement its own cursor](#give-every-sql-statement-its-own-cursor), demonstrate the failure mode when cursors are reused, and exit non-zero if either behavior changes.

| what you see | what it means | what to do |
|---|---|---|
| `ConsumedSourceWarning` and zero output rows (DuckDB) | a second statement ran on the same DuckDB connection | open a fresh `con.cursor()` for every streaming SQL query |
| backward clock refusal or a missing block of rows (ADBC) | another statement ran on a cursor before its first stream finished | keep one cursor per open stream until that stream completes |
| segmentation fault right after an early stream stop (ADBC) | the ADBC cursor closed before background reads drained | wait roughly 3 s before closing the cursor, or let process exit close it |
| bank refuses an out-of-order chunk | the SQL statement omitted `ORDER BY` on the clock column | add `ORDER BY <clock>` in SQL or sort before the bank |

When inputs already sit in Parquet files, scan them directly with `pl.scan_parquet` ([Run a bank in a query](run-a-bank-in-a-query.md)); when rows arrive from a custom Python iterator or live feed, drive chunks manually in [Run a bank in a Python loop](run-a-bank-in-a-python-loop.md).

## Give every SQL statement its own cursor

**Create a fresh cursor (`con.cursor()`) for every open SQL stream, because each cursor holds only one active result.** Reusing a connection or cursor while a stream is still unread corrupts or empties the results:

| database | mistake | result | warning or error |
|---|---|---|---|
| DuckDB | running a second statement on the same connection | first query returns zero rows | `ConsumedSourceWarning` |
| ADBC | executing another statement on a cursor before its first stream finishes | newer stream drops one block of rows while remaining clock-ordered, and older stream receives that block out of order (observed on SQLite: 198,976 and 201,024 of 200,000 rows) | none on the newer stream; a spec with `clock` refuses the backward step on the older stream |

## Wait before closing an ADBC cursor

**Do not close an ADBC cursor immediately after an early stream stop.** An early stop happens when a spec rejects a backward clock step or the consumer breaks out of the read. Wait roughly 3 s before closing the cursor, or leave it open until the process exits. Closing the cursor immediately caused a segmentation fault in testing on SQLite with `adbc_driver_manager` 1.12.0 and polars 1.44.2 over 200,000 rows; waiting or deferring close prevented the crash.

## Next steps

Extend this workflow with related guides and references:

- [Run a bank in a query](run-a-bank-in-a-query.md) — stream Parquet files lazily into a bank with `.rheon.fit_predict` and `sink_parquet`.
- [Put rows in clock order](put-rows-in-clock-order.md) — guarantee row order across Polars operations and recover from refused chunks.
- [Hand the output to Arrow](hand-the-output-to-arrow.md) — export bank predictions directly to pyarrow or DuckDB via Arrow PyCapsule.
- [Bound a run's memory](bound-memory.md) — cap bank state bytes and keep Polars streaming memory bounded.
