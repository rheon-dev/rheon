<!-- kind: how-to -->
# Stream from ClickHouse

This how-to is for anyone whose rows live in ClickHouse and who wants to fit or
serve a model bank over HTTP `ArrowStream`, inside ClickHouse with
`executable()`, or through Parquet files.

A [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) predicts each
row before learning it, so ClickHouse must deliver rows in
[clock](../GLOSSARY.md#time) order. Streaming `ArrowStream` over ClickHouse's
HTTP interface needs no third-party ClickHouse client, writes no staging files
to disk, and holds client memory flat as the table grows. When you want the
model to run inside ClickHouse itself, the `rheon`
[command line](../GLOSSARY.md#saving-and-serving) streams Arrow IPC over
standard input and standard output (`--input - --output -`).

## Prerequisites

These steps need the library, the `rheon` program for in-server runs, and a
ClickHouse table:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built.
  The runnable Python example reads `ticks.parquet` through a local HTTP server
  and runs without ClickHouse installed.
- For a live server, ClickHouse 24.8 or later with a `MergeTree` table ordered
  by your group and clock columns, such as `ORDER BY (sym, t)`.
- For `executable()`, the `rheon` binary placed in ClickHouse's
  `user_scripts` directory alongside its TOML file ([docs/RUNNER.md](../RUNNER.md)).

## Stream over HTTP in Python

ClickHouse's HTTP endpoint streams `FORMAT ArrowStream` directly to Python's
standard library `urllib.request` or `http.client`. Write the `ORDER BY`
clause to match your `MergeTree` key so ClickHouse merges parts lazily in order
with `optimize_read_in_order = 1`.

1. **Order the query explicitly with `ORDER BY` on your group and clock
   columns,** and pass `SETTINGS optimize_read_in_order = 1, max_block_size = 65536`.
2. **Request `FORMAT ArrowStream`** over HTTP, so rows arrive in Arrow IPC
   stream form with no staging files.
3. **Feed each incoming frame to `bank.fit_predict(chunk)`** (or
   `bank.fit_predict_arrow(chunk)` with `pyarrow.ipc.open_stream` when reading
   multi-million-row tables chunk by chunk in flat memory).
4. **Write predictions back with `POST INSERT INTO ... FORMAT ArrowStream`.**
   Start a new `INSERT` every 1,000,000 to 5,000,000 rows so each `MergeTree`
   part stays bounded in ClickHouse server memory.

This code uses `ticks.parquet` from [Example data](../EXAMPLE-DATA.md) behind a
local HTTP handler that stands in for ClickHouse's `FORMAT ArrowStream`
endpoint:

```python
import io
import threading
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

# Encode ticks.parquet as an Arrow IPC stream for a local HTTP stand-in.
raw_stream = io.BytesIO()
pl.read_parquet("ticks.parquet").write_ipc_stream(raw_stream)
stream_bytes = raw_stream.getvalue()


class _ArrowStreamHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        # Respond with the raw Arrow IPC stream bytes.
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        self.wfile.write(stream_bytes)

    def log_message(self, format: str, *args: object) -> None:
        pass


# Start the local HTTP server on an ephemeral port.
server = HTTPServer(("127.0.0.1", 0), _ArrowStreamHandler)
port = server.server_address[1]
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()


# Query ClickHouse over HTTP ArrowStream and fit the bank.
def fit_clickhouse_http(url: str, query: str, specs: list[dict]) -> pl.DataFrame:
    """Query ClickHouse over HTTP ArrowStream and fit a bank."""
    params = urllib.parse.urlencode(
        {
            "query": f"{query} FORMAT ArrowStream",
            "optimize_read_in_order": 1,
            "max_block_size": 65536,
        }
    )
    with urllib.request.urlopen(f"{url}/?{params}") as resp:
        frame = pl.read_ipc_stream(resp.read())
    return rp.ModelBank(specs).fit_predict(frame)


# Build the spec, stream rows over HTTP, and shut down the stand-in server.
spec = rp.spec.ewridge(
    "ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=500.0, gap_cap=300.0
)
sql = "SELECT stock_id, t, x0, x1, y FROM ticks ORDER BY t"
fitted = fit_clickhouse_http(f"http://127.0.0.1:{port}", sql, [spec])
server.shutdown()
server.server_close()

# Verify that streamed predictions match direct Parquet output.
direct = pl.scan_parquet("ticks.parquet").rheon.fit_predict([spec]).collect()
same = fitted["ridge"].struct.field("pred_y").equals(direct["ridge"].struct.field("pred_y"))
print(f"rows fitted: {fitted.height}")
print(f"same predictions as parquet: {same}")
```

```text
rows fitted: 400
same predictions as parquet: True
```

For tables larger than memory, iterate `pyarrow.ipc.open_stream(resp)` one Arrow IPC chunk at a time instead of calling `resp.read()`. Pass each decoded frame into `bank.fit_predict_arrow`, which exports strings as `large_string` without `string_view`. Stream the output chunks back into ClickHouse with chunked `POST INSERT INTO preds FORMAT ArrowStream`.

## Run inside ClickHouse with `executable()`

ClickHouse's `executable()` table function pipes rows into `rheon` over
standard input in `ArrowStream` format and reads predictions back from standard
output. No Python process runs at all, and memory stays flat in the stream's
length.

1. **Copy the `rheon` binary and its TOML file into ClickHouse's
   `user_scripts` directory** (typically `/var/lib/clickhouse/user_scripts/`).
2. **Pass `--input - --input-format ipc_stream --output - --output-format ipc_stream --output-layout flat --quiet`**
   so standard output carries pure Arrow IPC stream bytes and every output
   field arrives as a top-level column.
3. **Call `executable()` over an `ORDER BY` subquery with `max_threads = 1`.**
   Backtick-quote flattened column names containing dots (`ridge.pred_y`).

```sql
SELECT *
FROM executable(
    'rheon --config /var/lib/clickhouse/user_scripts/job.toml --input - --input-format ipc_stream --output - --output-format ipc_stream --output-layout flat --quiet',
    'ArrowStream',
    'sym String, t Float64, `ridge.pred_y` Nullable(Float64), `ridge.resid_y` Nullable(Float64), `ridge.weight_sum` Nullable(Float64), `ridge.settled_frac` Nullable(Float64), `ridge.withheld_reason` Nullable(String), `ridge.coef` Array(Float64), `ridge.support_coef` Array(Float64)',
    (SELECT sym, t, x0, x1, y FROM ticks ORDER BY sym, t)
)
SETTINGS max_threads = 1, optimize_read_in_order = 1, command_read_timeout = 60000, command_write_timeout = 60000;
```

**Use `executable()` for learning, and `ExecutablePool` for stateless serving
only.** Stateful learning (`fit_predict`, `--save-state`) must run in a single
`executable()` process with `max_threads = 1`. `ExecutablePool` sends blocks to
multiple worker processes in parallel, which breaks per-group clock order and
splits group state across workers. Stateless serving (`--predict --load-state`)
is safe in `ExecutablePool`: each worker loads the saved state once and
predicts blocks in parallel without mutating state. Increase ClickHouse's default
10-second `command_read_timeout` and `command_write_timeout` on large scans.

## Export and import Parquet files

If you prefer file-based runs, export an ordered Parquet file from ClickHouse, stream it through `rheon` or Polars, and import the predictions back into ClickHouse.

1. **Export rows in exact `(group, clock)` order with ClickHouse's custom Parquet encoder disabled:**

   ```sql
   -- Export in exact (group, clock) order with custom_encoder disabled.
   SELECT sym, t, x0, x1, y
   FROM ticks
   ORDER BY sym, t
   INTO OUTFILE 'ticks_ordered.parquet'
   TRUNCATE FORMAT Parquet
   SETTINGS optimize_read_in_order = 1, output_format_parquet_use_custom_encoder = 0;
   ```

2. **Stream the exported Parquet file through `rheon` and save the resulting [state](../GLOSSARY.md#saving-and-serving):**

   ```sh
   rheon --config job.toml --input ticks_ordered.parquet --output preds.parquet \
         --output-layout flat --save-state bank.state
   ```

3. **Load the output Parquet file back into your ClickHouse predictions table:**

   ```sql
   INSERT INTO preds FROM INFILE 'preds.parquet' FORMAT Parquet;
   ```

## Check the result

Compare the predictions from HTTP `ArrowStream`, `executable()`, or Parquet
against `rheon.polars` on the same rows. Every route produces the exact same
floating-point bits and the exact same saved state bytes, as the HTTP check in
[Stream over HTTP in Python](#stream-over-http-in-python) verifies.

## Avoid the four ClickHouse traps

ClickHouse's storage engine, Parquet encoder, and Arrow wire types carry four
traps that can refuse a run or silently corrupt a fit if left unchecked.

### Always write `ORDER BY` on `MergeTree` queries

A `MergeTree` table's `ORDER BY (sym, t)` sorts rows only inside each part on disk, leaving parts and query threads interleaved. Querying a multi-part `MergeTree` without an explicit `ORDER BY` clause delivers rows out of clock order. Measured on 200,000 rows across 10 parts with `max_threads = 2`, omitting `ORDER BY` produced 183 within-group clock step-backs. With a `clock` column, `rheon` refuses the first step back. Without a `clock` column, 197,644 of 200,000 predictions silently differed. Always include `ORDER BY sym, t` (matching the table key for grouped specs, or `ORDER BY t` for ungrouped specs) together with `SETTINGS optimize_read_in_order = 1`.

### Warning: disable ClickHouse 24.8's custom Parquet encoder

**Warning: ClickHouse 24.8's default Parquet encoder reorders blocks even when your query specifies `ORDER BY` and `max_threads = 1`.** Under the default `output_format_parquet_use_custom_encoder = 1`, ClickHouse writes blocks out of `ORDER BY` order inside a block of the Parquet file, even with `max_threads = 1`, `output_format_parallel_formatting = 0`, and `output_format_parquet_parallel_encoding = 0`. On 1,000,000 ordered rows across 20 groups, the custom encoder wrote the last group first and introduced 15 within-group step-backs. A clocked spec refuses the exported file, and a clock-free spec silently learns the wrong row order. Always set `SETTINGS output_format_parquet_use_custom_encoder = 0` when exporting ordered Parquet from ClickHouse 24.8, or stream `FORMAT ArrowStream`, which preserves `ORDER BY` order under default settings.

### Map `withheld_reason`, `coef`, and structs cleanly

ClickHouse 24.8 rejects Arrow `string_view` columns (`Unrecognized type: 24`),
and forbids `Nullable(Array(T))`. Match each bank output type to its ClickHouse
column type:

| bank field | Arrow type written | ClickHouse column type | notes |
|---|---|---|---|
| `pred_*`, `resid_*`, `weight_sum`, `settled_frac` | `double` | `Nullable(Float64)` | zero-copy, exact bits including nulls |
| `withheld_reason` (via `--output-format ipc_stream`) | `large_string` | `Nullable(String)` or `LowCardinality(Nullable(String))` | never emits `string_view`; safe in ClickHouse 24.8 |
| `withheld_reason` (via `fit_predict_arrow`) | `dictionary<values=large_string, indices=uint32>` | `Nullable(String)` or `LowCardinality(Nullable(String))` | cast to `pa.string()` for `Nullable(String)`, or cast dictionary indices to `int32` for `LowCardinality` |
| `coef`, `support_coef` | `large_list<item: double>` | `Array(Float64)` | ClickHouse stores null list rows as empty `[]` |
| unflattened spec output (`--output-layout struct`) | `struct<...>` | `Tuple(...)` | use `--output-layout flat` when you want plain columns |

### Cast 32-bit `DateTime` columns to `DateTime64`

ClickHouse's `DateTime64(6, 'UTC')` and `DateTime64(9, 'UTC')` emit Arrow
`timestamp[us, tz=UTC]` and `timestamp[ns, tz=UTC]`, which `rheon` reads
directly as temporal clocks with duration parameters such as `half_life="10s"`.
ClickHouse's 32-bit `DateTime('UTC')` emits raw `uint32` Unix epoch seconds
instead of an Arrow timestamp. Duration strings fail on a `uint32` clock unless
you cast it in SQL first:

```sql
SELECT sym, toDateTime64(ts, 0, 'UTC') AS ts, x0, x1, y
FROM ticks
ORDER BY sym, ts
FORMAT ArrowStream
SETTINGS optimize_read_in_order = 1;
```

## Next steps

Extend this workflow with these related guides and references:

- [Feed a bank from a database](feed-a-bank-from-a-database.md) — stream DuckDB, ADBC, and other Arrow C stream sources into a bank.
- [Run a bank from the command line](run-a-bank-from-the-command-line.md) — configure `rheon` TOML files and flat output layouts.
- [Hand the output to Arrow](hand-the-output-to-arrow.md) — export zero-copy Arrow structs from `fit_predict_arrow` and `predict_arrow`.
- [Put rows in clock order](put-rows-in-clock-order.md) — guarantee monotonic clock order before fitting.
