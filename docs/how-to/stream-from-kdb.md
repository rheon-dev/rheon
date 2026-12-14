<!-- kind: how-to -->
# Stream from kdb+

Stream rows from a kdb+ Historical Database (HDB) or tick plant through a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads). You can feed date-partitioned Parquet files in Python or pipe Arrow IPC streams straight into the `rheon` [command line](../GLOSSARY.md#saving-and-serving).

A kdb+ HDB stores one directory per trading date (`YYYY.MM.DD/table/`), usually splayed with `` `p#sym `` and time-ordered within each symbol. Streaming one trading date at a time with `save` and `load` between days keeps both q server memory and client memory bounded. The predictions match a single pass over the full history to the bit. For pipelines without Python, stream Arrow IPC bytes over a pipe directly into `rheon --input - --output -`.

## Prerequisites

These steps need the library, and for a live kdb+ HDB, a Parquet or Arrow IPC
exporter in q:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built.
  The runnable Python examples read `ticks.parquet` and `today.parquet` and run
  without kdb+ installed.
- For exporting from q, KX's open-source `arrowkdb` library (Apache-2.0) or any
  Parquet writer available in your q environment.
- For piped streaming without Python, the `rheon` binary
  ([docs/RUNNER.md](../RUNNER.md)).

## Stream a date-partitioned HDB through Parquet

Export each trading date in `(sym, time)` order, then stream the days in
chronological order through `rheon.polars` or `rheon`.

1. **Export each trading date from q in `` `sym`time xasc `` order** using
   `arrowkdb`. Avoid `select ... by sym`, which returns nested lists instead of
   flat rows.

   ```q
   / Export one trading date at a time in (sym, time) order to Parquet.
   .arrowkdb.pq.writeParquetFromTable[
       ":hdb_export/2024.01.02/ticks.parquet";
       `sym`time xasc select sym, time, x0, x1, y from ticks where date = 2024.01.02;
       ()!()
   ]
   ```

2. **Stream the exported dates in chronological order** with
   `pl.scan_parquet("hdb_export/*/ticks.parquet")`, or loop day by day saving
   and loading `bank.state` between trading days.
3. **Write predictions back into kdb+ through q, never by writing splayed
   binary files directly.** Splayed HDB tables store enumerated `sym` integer
   indices against the HDB's shared `sym` file. Load the output Parquet inside
   q with `arrowkdb` and enumerate with `.Q.en[hdbDir; tbl]` before saving, or
   upsert keyed prediction tables through a q writer process.

This code uses `ticks.parquet` and `today.parquet` from [Example data](../EXAMPLE-DATA.md) as two trading dates of a date-partitioned HDB. It compares a day-by-day `save`/`load` loop and a lazy multi-day query against one pass over the full history:

```python
from pathlib import Path

# Arrange two trading days as YYYY.MM.DD/ticks.parquet directories.
day1 = Path("hdb_export/2024.01.02")
day2 = Path("hdb_export/2024.01.03")
day1.mkdir(parents=True, exist_ok=True)
day2.mkdir(parents=True, exist_ok=True)
pl.read_parquet("ticks.parquet").write_parquet(day1 / "ticks.parquet")
pl.read_parquet("today.parquet").write_parquet(day2 / "ticks.parquet")

spec = rp.spec.ewridge(
    "ridge",
    targets=["y"],
    features=["x0", "x1"],
    group="stock_id",
    clock="t",
    half_life=500.0,
    gap_cap=300.0,
    min_weight=5.0,
)

# 1. Day-by-day HDB loop, saving and loading bank state between trading days.
state_file = Path("hdb_bank.state")
daily_preds = []
for i, day_file in enumerate(sorted(Path("hdb_export").glob("*/ticks.parquet"))):
    bank = rp.ModelBank([spec]) if i == 0 else rp.ModelBank.load(state_file, specs=[spec])
    daily_preds.append(bank.fit_predict(pl.read_parquet(day_file)))
    bank.save(state_file)
loop_out = pl.concat(daily_preds)

# 2. Lazy multi-day scan across the sorted date directories.
(
    pl.scan_parquet("hdb_export/*/ticks.parquet")
    .rheon.fit_predict([spec], save_state="lazy_bank.state", chunk_size=200)
    .sink_parquet("hdb_preds.parquet")
)
lazy_out = pl.read_parquet("hdb_preds.parquet")

# 3. Single-pass oracle over both days together.
full = pl.concat([pl.read_parquet("ticks.parquet"), pl.read_parquet("today.parquet")])
oracle_bank = rp.ModelBank([spec])
oracle_out = oracle_bank.fit_predict(full)

# Compare both streaming paths and their saved states against the oracle.
loop_ok = loop_out["ridge"].struct.field("pred_y").equals(oracle_out["ridge"].struct.field("pred_y"))
lazy_ok = lazy_out["ridge"].struct.field("pred_y").equals(oracle_out["ridge"].struct.field("pred_y"))
state_ok = state_file.read_bytes() == Path("lazy_bank.state").read_bytes() == oracle_bank.save_bytes()
print(f"rows across 2 days: {loop_out.height}")
print(f"day-by-day loop matches oracle: {loop_ok}")
print(f"lazy scan matches oracle: {lazy_ok}")
print(f"saved state bytes match: {state_ok}")
```

```text
rows across 2 days: 800
day-by-day loop matches oracle: True
lazy scan matches oracle: True
saved state bytes match: True
```

## Pipe an Arrow IPC stream into the command line

When a q exporter, a Python bridge, or a shell pipeline writes Arrow IPC stream
bytes, pipe them directly through `rheon` over standard input and standard
output with no temporary files.

1. **Write a TOML configuration** listing your specs and set `input = "-"`, `output = "-"`, `input_format = "ipc_stream"`, and `output_format = "ipc_stream"` (or pass those flags on the command line).
2. **Stream Arrow IPC chunks into `rheon`'s standard input** in `(sym, time)` order, and read the output Arrow IPC stream from standard output. Add `--quiet` so standard error stays empty on success, and `--save-state bank.state` to save state after each day.
3. **Pass `--load-state bank.state --predict`** on a serving pipe when you want predictions without learning.

```sh
# Pipe an Arrow IPC stream in and out, saving state at the end of the day.
cat day.arrows | rheon --config job.toml \
    --input - --input-format ipc_stream \
    --output - --output-format ipc_stream \
    --output-layout flat --save-state bank.state --quiet > preds.arrows
```

Each incoming Arrow IPC chunk is processed and flushed to standard output immediately, so memory stays flat regardless of how many rows cross the pipe. Strings and `withheld_reason` leave as standard Arrow `large_string` rather than `string_view`, so `arrowkdb` and `pyarrow` read them directly.

## Check the result

Compare the predictions and saved state bytes from your day-by-day loop or
piped Arrow IPC run against a single-pass `rheon.polars` fit on the same rows.
Every route yields the exact same `pred_y` bits and saved state bytes, as the
check in [Stream a date-partitioned HDB through
Parquet](#stream-a-date-partitioned-hdb-through-parquet) verifies.

## Avoid the four kdb+ traps

Four details of kdb+'s query semantics, binary encoding, and text exports need
care before rows enter a model bank.

### Sort flat rows with `xasc`, never `select ... by sym`

In q, `select ... by sym` returns a keyed table with nested-list columns (one list per symbol) instead of a flat row-ordered table. Use `` `sym`time xasc select sym, time, x0, x1, y from ticks where date = d `` so rows arrive flat and monotonic in `time` within each `sym`. When an HDB date directory already carries `` `p#sym `` with strictly ordered `time` per symbol, `select ... from ticks where date = d` preserves that order and `rheon`'s clock check refuses any step back.

### Shift kdb+'s `2000-01-01` temporal epoch

kdb+ counts `timestamp` values in nanoseconds since `2000-01-01T00:00:00Z` and
`date` values in days since `2000-01-01`, whereas Arrow and Polars use the Unix
epoch `1970-01-01T00:00:00Z`. `arrowkdb` applies this shift automatically when
exporting Parquet or Arrow IPC. If you decode raw kdb+ binary buffers or IPC
messages yourself, add the exact epoch offset before passing the column to
`rheon`:

| kdb+ type | offset to Unix / Arrow epoch | Arrow / Polars type |
|---|---|---|
| `timestamp` (`12h`) | `+946_684_800_000_000_000` ns | `Datetime("ns", "UTC")` |
| `date` (`14h`) | `+10_957` days | `Date` (`date32[day]`) |
| `timespan` (`16h`) | `0` (duration in ns) | `Duration("ns")` |

### Convert in-band null sentinels to Arrow nulls

kdb+ encodes nulls and temporal infinities as in-band sentinel numbers instead
of a separate validity bitmap. Passing raw sentinels into `rheon` feeds
extreme numbers into the fit or triggers a clock step-back refusal. Convert
every sentinel to an Arrow/Polars null before calling the bank:

| kdb+ type | null sentinel | raw value | handling |
|---|---|---|---|
| `timestamp` (`12h`) | `0Np` | `i64::MIN` | set null validity bit (refuse `±0Wp`) |
| `date` (`14h`) | `0Nd` | `i32::MIN` | set null validity bit (refuse `±0Wd`) |
| `long` / `int` / `short` (`7h`/`6h`/`5h`) | `0Nj` / `0Ni` / `0Nh` | signed integer `MIN` | set null validity bit |
| `float` / `real` (`9h`/`8h`) | `0n` / `0ne` | IEEE `NaN` | set null validity bit (`rheon` also treats `NaN` as null) |
| `symbol` (`11h`) | `` ` `` | `""` | keep or map empty symbol to null as your schema expects |

### Prefer Parquet or Arrow IPC over CSV

Exporting a kdb+ table to CSV hits three limits compared with Parquet or Arrow
IPC:

- `rheon`'s CSV reader reads ISO-8601 timestamp text as `String`, so temporal
  durations such as `half_life = "60s"` are refused. CSV pipelines must export
  integer nanoseconds (`"j"$time`) and pass numeric `half_life`.
- CSV carries no native list type, so `List(Float64)` fields such as `coef` are
  written as JSON text strings (`str.json_decode(pl.List(pl.Float64))` reads
  them back).
- CSV files are roughly `2.8x` larger on disk than Parquet for the same tick
  stream.

Use Parquet (`arrowkdb`) or Arrow IPC (`ipc` / `ipc_stream`) whenever possible.

## Next steps

Extend this workflow with these related guides and references:

- [Resume from a saved state](resume-from-a-saved-state.md) — carry bank state across daily files with exact continuity.
- [Run a bank from the command line](run-a-bank-from-the-command-line.md) — configure `rheon` TOML files and `ipc_stream` flags.
- [Feed a bank from a database](feed-a-bank-from-a-database.md) — stream Arrow C stream sources into a bank in Python.
- [Put rows in clock order](put-rows-in-clock-order.md) — guarantee monotonic clock order within each group.
