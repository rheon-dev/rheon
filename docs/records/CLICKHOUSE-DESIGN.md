<!-- kind: record -->
# ClickHouse integration (`rheon.clickhouse`): design and measurements

*Status: design record and live benchmark measurements before implementation (PLAN 483, 2026-12-09), on `v2.1.0` (`143eb1f23` + `delegate/2026-12-06`). No product code or `pyproject.toml` extras changed; awaits user choices in Section 8.*

This record evaluates all four routes listed in PLAN 483 against a live ClickHouse `24.8.14.39` server (`clickhouse/clickhouse-server:24.8-alpine`, bounded to 1 vCPU and 2 GiB RAM), verifies bit-for-bit identity against `rheon.polars`, documents four empirical ClickHouse wire-format and ordering traps discovered during measurement, specifies the exact `rheon-cli` delta for in-server execution, audits licenses and CLAUDE.md rule 12, and frames the decisions required before implementation.

---

## 1. Benchmark environment and workload

- **Host:** `AMD EPYC 9B14` (`x86_64`, 4 vCPUs, 15 GiB RAM), Linux.
- **CPU and memory isolation:** ClickHouse `24.8.14.39` container pinned to `--cpus=1 --cpuset-cpus=1 --memory=2g --memory-swap=2g` with `max_threads = 1`; Python / `rheon-cli` client pinned to `taskset -c 0 nice -n 10` with `POLARS_MAX_THREADS=1`, `RHEON_MAX_THREADS=1`, `RAYON_NUM_THREADS=1` (total host cap `<= 2` vCPUs, `< 7.5 GiB` RAM). Load average `1.50` start to `2.10` end.
- **Software:** `rheon 2.1.0` (`--release` wheel and `rheon-cli`), `polars 2.1.0`, `pyarrow 25.0.1`, ClickHouse `24.8.14.39`.
- **Dataset (seeded synthetic, no tracked data files):** `N in {250_000, 1_000_000, 2_000_000}` rows across `20` groups (`sym = "G00".."G19"`), uneven exponential clock `t` (`Float64`), `8` features (`x0..x7` with 1% nulls in `x0`), and `1` target `y` (2% nulls), ingested into `ENGINE = MergeTree ORDER BY (sym, t)` across `10` interleaved parts (`5` parts at `250k`) so every part spans every group.
- **Model spec:** `ewridge("ridge", targets=["y"], features=["x0", ..., "x7"], group="sym", clock="t", half_life=500.0, gap_cap=100.0, min_weight=5.0, standardize=True)` (state size `84,472` B; emits `pred_y`, `resid_y`, `weight_sum`, `settled_frac`, `withheld_reason` Enum, and `List(Float64)` `coef` / `support_coef`).
- **Oracle:** In-memory `rheon.polars.ModelBank([spec]).fit_predict(df)` (`0.713 s` at `1M` rows, state SHA-256 `3fa3b10b...`). Every route below is checked for **exact IEEE-754 bit identity** on `pred_y`, `resid_y`, `weight_sum`, exact string equality on `withheld_reason` (null-equal), and exact byte-for-byte equality on `bank.save_bytes()`.

---

## 2. Measured routes: `(a)` Read, `(b)` Write, and `(d)` Parquet baseline

### 2.1 One-million-row throughput, memory, and bit-identity (`1,000,000` rows, `20` groups, `k = 8`)

| Route | End-to-end wall (s) | Throughput (rows/s) | First batch (ms) | Client `VmHWM` (MiB) | Client `RssAnon` (MiB) | CH server mem (MiB) | Bit-identical & state SHA |
|---|---:|---:|---:|---:|---:|---:|---|
| Oracle: in-memory `rheon.polars` (`fit_predict`) | `0.713` | `1,402,721` | — | — | — | — | reference |
| **`(d1)` Baseline Parquet -> `rheon.polars` -> CH** (`INTO OUTFILE` `0.944 s`, `75.5 MB` + lazy `sink_parquet` `0.868 s` + `FROM INFILE` `0.312 s`) | `2.123` | `470,965` | — | `272.8` | `202.9` | `60.8` (export) | **PASS** (`0` bit diffs, exact SHA) |
| **`(d2)` Baseline Parquet -> `rheon-cli` (`flat`) -> CH** (`INTO OUTFILE` `0.944 s` + CLI `2.480 s` + `FROM INFILE` `0.312 s`) | `3.736` | `267,687` | — | `204.8` | — | `60.8` (export) | **PASS** (`0` bit diffs, exact SHA) |
| `(d3)` Local `rheon-cli` IPC File in/out (`flat`, no CH I/O; isolates Parquet codec) | `1.801` | `555,137` | — | `237.5` | — | — | — |
| **`(a1)` HTTP `ArrowStream` read -> `ModelBank.fit_predict_arrow`** (`optimize_read_in_order=1`, `max_block_size=65536`, `16` batches) | `0.783` | **`1,277,354`** | `85.9` | **`193.2`** | `115.2` | `69.5` | **PASS** (exact state SHA) |
| `(a1')` Same with `optimize_read_in_order=0` (full server sort) | `0.810` | `1,234,965` | `102.1` | `192.7` | `114.6` | `95.2` (`+37%`) | **PASS** (exact state SHA) |
| `(a2)` HTTP `ArrowStream` -> `pl.scan_arrow_c_stream` -> `fit_predict_batches` | `0.797` | `1,255,319` | `153.1` | `270.7` | `192.9` | `69.5` | **PASS** (exact state SHA) |
| **`(a)+(b)` Full HTTP `ArrowStream` round-trip** (`SELECT ... ORDER BY` -> `fit_predict_arrow` -> chunked `POST INSERT ... FORMAT ArrowStream`, `51.6 MB` wire) | **`0.914`** | **`1,093,618`** | `81.4` | **`202.8`** | `108.5` | `69.5` R / `77.8` W | **PASS** (`0` bit diffs on CH read-back, exact SHA) |

Key takeaways:

- **Zero-dep HTTP `ArrowStream` round-trip `(a)+(b)` runs at `1.09M rows/s` (`0.914 s`) — `2.32x` faster than `(d1)` Parquet (`2.123 s`) and `4.09x` faster than `(d2)` CLI Parquet (`3.736 s`)**, with zero staging files on disk and lower client peak RSS (`202.8 MiB` vs `272.8 MiB`).
- Note why `(d2)` `rheon-cli` took `2.480 s` vs `(d1)` `rheon.polars` `0.868 s`: `(d1)` projected only `6` output columns (`sym`, `t`, `pred_y`, `resid_y`, `weight_sum`, `withheld_reason`) before `sink_parquet`, whereas `rheon-cli` kept all `11` input columns plus `7` flat output columns including the two `List(Float64)` columns (`coef`, `support_coef`). Using IPC File (`(d3)`) cut CLI wall time from `2.480 s` to `1.801 s`.
- Comparing `(a1)` (`193.2 MiB`) against `(a2)` (`270.7 MiB`): iterating `pyarrow.ipc.open_stream(http_resp)` directly into `bank.fit_predict_arrow` avoids Polars' scan read-ahead buffer (`-77.5 MiB` `VmHWM`, `1.8x` faster time-to-first-batch).
- Matching the SQL `ORDER BY (sym, t)` to the table's `MergeTree ORDER BY (sym, t)` lets `optimize_read_in_order = 1` merge active parts lazily in `69.5 MiB` server RAM instead of materializing a `95.2 MiB` sort buffer (`+37%` with `optimize_read_in_order = 0`).

### 2.2 Memory-flatness scaling (`250k -> 1M -> 2M` rows, isolated child processes)

Each scale ran `(a)+(b)` (`SELECT ... ORDER BY sym, t FORMAT ArrowStream` -> `ModelBank.fit_predict_arrow` -> chunked `POST INSERT INTO ... FORMAT ArrowStream`) in a fresh child process pinned to CPU 0 (`base VmHWM = 107.4 MiB`, `RssAnon = 51.4 MiB` after Python + `rheon` + `polars` + `pyarrow` import):

| Rows | Arrow batches (`min..max`) | Wire sent (MB) | End-to-end wall (s) | Throughput (rows/s) | Client `VmHWM` (MiB) | Client `RssAnon` (MiB) | CH read mem (MiB) | CH write mem (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `250,000` | `4` (`53,392..65,536`) | `12.9` | `0.295` | `846,486` | `204.2` | `128.3` | `32.8` | `18.8` |
| `1,000,000` | `16` (`16,960..65,536`) | `51.6` | `0.914` | `1,093,618` | `202.8` | `108.5` | `69.5` | `77.8` |
| `2,000,000` | `31` (`33,920..65,536`) | `103.3` | `1.745` | `1,145,946` | `205.9` | `127.2` | `102.1` | `98.5` |

- **Client memory is strictly flat (`204.2 -> 202.8 -> 205.9 MiB`, `+1.6 MiB` across an `8x` row increase):** `O(batch + state)`, proving unbounded table sizes stream cleanly through a small client.
- **Server-side write memory note:** Because one HTTP `INSERT` builds one MergeTree part in ClickHouse RAM before committing, ClickHouse write `memory_usage` grows with the rows in a single `INSERT` (`18.8 -> 77.8 -> 98.5 MiB`). A production `(b)` writer MUST roll over to a fresh `INSERT` transaction every `flush_rows` (e.g. `1,000,000`–`5,000,000` rows, matching ClickHouse's recommended `~1M`-row part size) so server memory stays bounded too.

---

## 3. Empirical ClickHouse `24.8` ordering and wire-format traps

Four concrete pitfalls surfaced directly against live ClickHouse `24.8.14.39` and MUST be encoded in `rheon.clickhouse` (and documented for route `(d)`):

### Trap 1 — Missing `ORDER BY` on a multi-partition `MergeTree`

Measured on a `200,000`-row, `10`-partition `MergeTree` (`PARTITION BY part_id ORDER BY (sym, t)`) queried with `SETTINGS max_threads = 2`:

| Query | Within-group step-backs | Behavior with `clock="t"` | Behavior with row-count clock (no `clock=`) |
|---|---:|---|---|
| `SELECT ... FROM ticks_mp FORMAT ArrowStream` (no `ORDER BY`) | **`183`** | **Refused** at row `0` (`clock column "t" steps back by 10000`) | **Silent corruption:** `197,644 / 200,000` (`98.8%`) predictions differ; `max_abs_diff = 128.36`, `mean_abs_diff = 0.0665`, state differs |
| `SELECT ... FROM ticks_mp ORDER BY sym, t FORMAT ArrowStream` | **`0`** | **Exact:** `0` bit diffs, exact state SHA-256 | **Exact:** `0` bit diffs, exact state SHA-256 |

**Design consequence:** `rheon.clickhouse` must take explicit ordering columns (or assert/wrap `ORDER BY` in its helper) and document that `MergeTree ORDER BY (sym, t)` is a storage sort inside each part, **not** a query output order across parts or threads. For single-group or globally ordered streams, `ORDER BY t` suffices; for grouped banks without cross-group operators, `ORDER BY sym, t` matches a `(sym, t)` primary key and enables `optimize_read_in_order = 1`.

### Trap 2 — ClickHouse `24.8` default Parquet custom encoder breaks `ORDER BY`!

Even with an explicit `ORDER BY sym, t`, `max_threads = 1`, `output_format_parallel_formatting = 0`, AND `output_format_parquet_parallel_encoding = 0`, ClickHouse `24.8.14.39`'s default setting `output_format_parquet_use_custom_encoder = 1` **reordered blocks inside the output Parquet row group**:

- On `1,000,000` rows (`16` blocks): wrote `G19` (`t = 31447.18`) first and `G01` last, producing **`15` within-group step-backs** (immediately refused by `rheon` on `clock="t"`, and silently corrupting a clock-free model!).
- On `200,000` rows: wrote `G19` (`t = 6201.80`) first, producing **`3` within-group step-backs**.
- Setting `output_format_parquet_use_custom_encoder = 0` (the Arrow C++ Parquet encoder) restored exact `ORDER BY` order (`G00`, `0` step-backs, `0` bit diffs against `rheon.polars`).
- `FORMAT ArrowStream` preserved exact `ORDER BY` order with default settings (`0` step-backs across all `16` / `31` batches).

**Design consequence:** Any documentation for route `(d)` (`INTO OUTFILE ... FORMAT Parquet`) MUST instruct ClickHouse `24.8` users to pass `SETTINGS output_format_parquet_use_custom_encoder = 0` (or verify monotonicity on read) — and this is a strong practical reason to prefer `ArrowStream` `(a)` over Parquet export `(d)`.

### Trap 3 — `ArrowStruct` `withheld_reason` (`string_view` dictionary) rejected by ClickHouse `24.8` and `pyarrow 25.0.1` `.cast()`

Probed directly on `ModelBank.fit_predict_arrow` output (`ArrowStruct`):

| `ArrowStruct` field | Exported Arrow type | Direct ClickHouse `24.8` `ArrowStream` `INSERT` | Recommended write normalization |
|---|---|---|---|
| `pred_y`, `resid_y`, `weight_sum`, `settled_frac` | `double` | **OK** (`Nullable(Float64)`); `0` bit diffs including nulls | Pass through zero-copy |
| `withheld_reason` | `dictionary<values=string_view, indices=uint32>` | **FAIL** (`Code: 1002 ... Invalid: Unrecognized type: 24` — Arrow `Utf8View` unsupported in CH 24.8); `pyarrow 25.0.1` `arr.cast(pa.string())` also fails (`array_take` has no kernel for `(string_view, uint32)`) | Normalize dictionary via `pa.DictionaryArray.from_arrays(arr.indices.cast(pa.int32()), arr.dictionary.cast(pa.string()))` -> **OK** directly into `LowCardinality(Nullable(String))`, or `.cast(pa.string())` into `Nullable(String)` |
| `coef`, `support_coef` | `large_list<item: double>` | **OK** directly into `Array(Float64)` (null rows become empty `[]`: `198` empty, `2` populated on 200 rows) | Pass through zero-copy (document null -> `[]`, since ClickHouse forbids `Nullable(Array(T))`) |
| Sub-struct of flat fields | `struct<...>` | **OK** directly into `Tuple(...)` | Flat columns default (matching `rheon-cli --output-layout flat`), optional `Tuple` when schema matches |

### Trap 4 — ClickHouse `ArrowStream` read type mapping (especially 32-bit `DateTime`)

Probed on a `100,000`-row ClickHouse table (`10` groups, `12` Arrow batches) read via `SELECT ... ORDER BY sym, ts9 FORMAT ArrowStream`:

| ClickHouse column type | Arrow type emitted by CH `24.8` | Compatible with `rheon` directly? |
|---|---|---|
| `LowCardinality(String)` | `string` (unless `output_format_arrow_low_cardinality_as_dictionary=1`) | Yes (group / session / class label) |
| `DateTime64(9, 'UTC')` | `timestamp[ns, tz=UTC]` | **Yes** — temporal clock verified **bit-identical** (`0` diffs, exact state bytes, `half_life="10s"`, `gap_cap="5s"`) |
| `DateTime64(6, 'UTC')` | `timestamp[us, tz=UTC]` | **Yes** — temporal clock verified **bit-identical** (`0` diffs, exact state bytes) |
| `DateTime('UTC')` (32-bit) | **`uint32`** (raw Unix epoch seconds!) | **Caveat:** arrives as integer `UInt32`, NOT temporal `Datetime`! Duration strings (`"10s"`) will fail unless cast in SQL via `toDateTime64(ts, 0, 'UTC')` |
| `Date32` | `date32[day]` | Yes (temporal `Date` clock) |
| `Float32`, `Float64`, `Nullable(Float64)`, `Int64`, `UInt64` | `float`, `double`, `int64`, `uint64` | Yes (`NumArray` / `F64` / `I64` / `U64`, exact bit-identity) |

---

## 4. Architecture for `rheon.clickhouse` and the Polars-free boundary

PLAN 483 places `rheon.clickhouse` beside `rheon.polars` on the Polars-free top level (task 395). Inspecting `crates/rheon-py/src/lib.rs` reveals one concrete boundary prerequisite:

- **Today's boundary:** `PyModelBank.fit_predict_arrow(df: PyDataFrame)` (`crates/rheon-py/src/lib.rs:603`) exports output via Arrow PyCapsule (`ArrowStruct.__arrow_c_array__`), but still accepts input as `pyo3_polars::PyDataFrame` (which requires `polars` installed in Python).
- **Making `rheon.clickhouse` genuinely Polars-free (zero `rheon[polars]` dependency):**
  - `docs/ARROW-SOURCES.md` §4 and `crates/rheon-polars/tests/arrow_capsule_import.rs` already proved that `polars-arrow = "=0.55.2"` (already linked into `_rheon`) can import Arrow C Data Interface structs (`ArrowArray::empty()` + `import_array_from_c` / `import_field_from_c`) and C streams (`ArrowArrayStreamReader`) safely with zero new crates and zero Python `polars` import (task 86).
  - Adding `PyModelBank.fit_predict_arrow_batch(record_batch)` (accepting any `__arrow_c_array__` struct / `RecordBatch` capsule) — or `fit_predict_ipc_stream` using `polars-arrow`'s already-linked `io_ipc` `StreamReader` — lets `rheon.clickhouse` feed ClickHouse `RecordBatch`es straight into `rheon_polars::Bank::fit_predict_arrow` without installing `polars` at all.
  - Meanwhile, if `polars` IS installed, converting `pl.DataFrame(batch)` is already zero-copy via the Arrow C Data Interface and runs at `1.28M rows/s` (Section 2.1).

### Proposed Python API shape (`rheon.clickhouse`)

Keep the surface narrow and explicit about ordering, batching, and state:

```python
# (a) Read-only streaming fit / predict (yields ArrowStruct or pyarrow.RecordBatch per chunk)
bank = ModelBank([spec])  # Polars-free core bank, or rp.ModelBank
for batch in rheon.clickhouse.fit_predict_batches(
    client,
    query="SELECT sym, t, x0, ..., y FROM ticks ORDER BY sym, t",
    bank=bank,
    order_checked=True,        # refuses queries lacking ORDER BY unless explicitly overridden
    settings={"optimize_read_in_order": 1, "max_block_size": 65536},
):
    ...

# (a)+(b) Streaming read -> fit_predict -> batched write-back (flushes INSERT every flush_rows)
stats = rheon.clickhouse.fit_predict_table(
    client,
    source_query="SELECT sym, t, x0, ..., y FROM ticks ORDER BY sym, t",
    dest_table="preds",
    bank=bank,
    keep_columns=["sym", "t"],
    include_coef=False,        # flat predictions by default; opt-in Array(Float64) coef
    flush_rows=1_000_000,      # bounds ClickHouse per-INSERT MergeTree part memory
)
```

---

## 5. Route `(c)`: In-server ClickHouse executable table function / UDF (`rheon-cli`)

ClickHouse's `executable` table function pipes rows over `stdin` in `ArrowStream` format and reads result rows from `stdout` in `ArrowStream` format:

```sql
SELECT *
FROM executable(
    'rheon --config /var/lib/clickhouse/user_scripts/job.toml --input - --output - --input-format arrow_stream --output-format arrow_stream --output-layout flat --quiet',
    'ArrowStream',
    'sym String, t Float64, ridge_pred_y Nullable(Float64), ridge_resid_y Nullable(Float64), ridge_weight_sum Nullable(Float64), ridge_withheld_reason Nullable(String)',
    (SELECT sym, t, x0, x1, x2, x3, x4, x5, x6, x7, y FROM ticks ORDER BY sym, t)
)
SETTINGS max_threads = 1, optimize_read_in_order = 1;
```

### Exact minimal delta in `crates/rheon-polars` and `crates/rheon-cli`

Inspection of `crates/rheon-polars/Cargo.toml:33`, `crates/rheon-polars/src/runner.rs:136–207, 960–1025, 1745–1792`, and `crates/rheon-cli/src/main.rs:515–611` shows **zero new crates are needed** (`polars-arrow = "=0.55.2"` is already linked with `features = ["io_ipc"]`, which provides `polars_arrow::io::ipc::read::StreamReader` and `polars_arrow::io::ipc::write::StreamWriter`):

1. **`Format::IpcStream` (CLI name `arrow_stream` or `ipc_stream`) in `crates/rheon-polars/src/runner.rs`:**
   - Current `Format::Ipc` uses Arrow IPC **File** format (`LazyFrame::scan_ipc` / `IpcWriter`), which requires random-access seeks to the trailing footer and cannot stream over a Unix pipe.
   - Add `Format::IpcStream` using `polars_arrow::io::ipc::read::StreamReader` wrapped as an `Input::Batches` iterator (streaming block-by-block from `BufReader<StdinLock>`, converting each `Chunk<Box<dyn Array>>` directly to `DataFrame` without buffering the whole stream) and `polars_arrow::io::ipc::write::StreamWriter` writing each augmented chunk immediately to `BufWriter<StdoutLock>` and flushing per chunk.
   - Normalize `Utf8View` (`string_view`) dictionary values (`withheld_reason`) to standard `Utf8` (`string`) when emitting `Format::IpcStream` (or pass Polars `CompatLevel::oldest()` when converting schema to Arrow) so ClickHouse `24.8` does not fail with `Unrecognized type: 24` (Section 3, Trap 3)!
2. **Stdio paths (`--input -` and `--output -`) in `crates/rheon-polars/src/runner.rs` and `crates/rheon-cli/src/main.rs`:**
   - Bypass `check_parent`, `check_writable`, `check_distinct_paths`, and `AtomicFile` temp-and-rename when `input == "-"` or `output == "-"`; refuse `-` with non-streaming seek formats (`Parquet`, `Ipc` file) and require explicit `--input-format` / `--output-format` when `-` has no extension.
   - In `crates/rheon-cli/src/main.rs:589–610`, when `output == "-"`, suppress `println!` summary and readiness lines (or route them to `stderr` when not `--quiet`) so `stdout` carries pure `ArrowStream` bytes.
   - Optional column separator flag (`--flat-separator _` beside default `.`) or SQL column renaming, since ClickHouse column names containing `.` require backtick quoting in `executable(...)` schemas.

### Operational constraints of `executable` vs `ExecutablePool`

- **Stateful learning (`fit_predict`, `--save-state`):** MUST use single-process `executable(...)` (NOT `ExecutablePool`) over an `ORDER BY` subquery with `max_threads = 1`. `ExecutablePool` dispatches arbitrary blocks across up to `pool_size` persistent worker processes in parallel, which breaks per-group clock ordering and splits group state across workers. Writing `--save-state` also requires single-writer file permissions inside ClickHouse's `user_scripts` sandbox (or a dedicated state volume).
- **Stateless scoring (`--predict --load-state`):** **IS** safe in `ExecutablePool`: each worker loads the immutable saved bank once on startup (amortizing `load_state` across queries) and scores incoming ArrowStream blocks concurrently with zero state mutation.
- **Timeouts:** ClickHouse defaults `command_read_timeout` / `command_write_timeout` to `10,000 ms`; large `executable` scans must raise these settings if any chunk or initial sort pauses past 10 s.

---

## 6. Dependency, license, and CLAUDE.md Rule 12 audit

| Component | Role | License | Static linking (Rule 12) | Policy / platform notes |
|---|---|---|---|---|
| **Stdlib HTTP (`http.client` / `urllib`) + `pyarrow`** | Zero-client-dep HTTP `ArrowStream` `(a)+(b)` | PSF-2.0 + `Apache-2.0` | None | `pyarrow` is already in `dev` (`pyproject.toml:188`, `Apache-2.0`). Zero extra client package, verified `1.09M rows/s` round-trip. Lacks ClickHouse-native LZ4/Zstd HTTP compression negotiation, connection pooling, retries, and ClickHouse Cloud proxy helpers. |
| **`clickhouse-connect`** (ClickHouse Inc.) | Official Python HTTP client (`query_arrow_stream`, `insert_arrow`) | **`Apache-2.0`** (deps: `urllib3` MIT, `certifi` MPL-2.0, `zstandard` BSD-3-Clause, `lz4` BSD-3-Clause, `pytz` MIT; `[arrow]` adds `pyarrow` Apache-2.0) | None (pure Python + optional Cython wheel installed by user via extra) | Fully OSI-open (`test_dependency_policy.py` compatible). Adds HTTP compression, TLS/cloud auth, session/settings handling, and `query_arrow_stream` / `insert_arrow`. Requires user approval to add `clickhouse` extra to `pyproject.toml` (`test_dependency_policy.py:75` currently locks extras to `{"polars", "numpy"}`). |
| **Native Rust `polars-arrow` `io_ipc`** | Polars-free & PyArrow-free `ArrowStream` reader/writer inside `_rheon` and `rheon-cli` | `MIT` (`polars-arrow =0.55.2`, already linked) | **None new** (`io_ipc` feature is already enabled in `crates/rheon-polars/Cargo.toml:33`) | Eliminates even `pyarrow` from pure-HTTP `(a)+(b)` and powers `(c)` CLI stdio `ArrowStream` with zero binary bloat. |
| **`chdb`** (ClickHouse Inc., dev/test candidate) | Embedded in-process ClickHouse engine | **`Apache-2.0`** | Dev-only (not shipped) | **Major CI caveat:** wheel is `> 100 MB` download (`~350 MB` unpacked) and publishes **Linux & macOS wheels only — no Windows wheels**. Adding `chdb` unconditionally to `[dependency-groups] dev` would break Windows CI legs and inflate every contributor's `uv sync`. |
| **Docker `clickhouse/clickhouse-server:24.8-alpine`** (CI service container) | Real server integration test in CI | **`Apache-2.0`** | None | Pulls in `~9 s` (`~143 MB` compressed), runs in a dedicated Linux CI job (`services:` in GitHub Actions) bounded to 1–2 GB RAM, tests real HTTP `ArrowStream`, `MergeTree` multi-part ordering, and `executable(...)`. Pair with an in-process Python HTTP `ArrowStream` mock server for cross-OS unit tests on macOS and Windows (zero tracked data files, hard rule 1). |

---

## 7. Route `(d)` baseline recipe (works today on `v2.1.0`)

Until `rheon.clickhouse` ships, users can run ClickHouse with `rheon` today via Parquet with exact bit-for-bit parity (taking care to disable ClickHouse `24.8`'s reordering custom Parquet encoder):

```sql
-- 1. Export in exact (group, clock) order (custom_encoder=0 prevents CH 24.8 block reordering)
SELECT sym, t, x0, x1, x2, x3, x4, x5, x6, x7, y
FROM ticks
ORDER BY sym, t
INTO OUTFILE 'ticks_ordered.parquet'
TRUNCATE FORMAT Parquet
SETTINGS optimize_read_in_order = 1, output_format_parquet_use_custom_encoder = 0;
```

```sh
# 2. Stream through rheon-cli (or pl.scan_parquet(...).rheon.fit_predict(...).sink_parquet(...))
rheon --config job.toml --input ticks_ordered.parquet --output preds.parquet \
      --output-layout flat --save-state bank.state
```

```sql
-- 3. Ingest predictions back into ClickHouse
INSERT INTO preds FROM INFILE 'preds.parquet' FORMAT Parquet;
```

---

## 8. Questions for the user before building

1. **Build priority across `(a)–(d)`:** Recommend shipping **(1)** a short how-to documenting baseline `(d)` (including the `ORDER BY` and `output_format_parquet_use_custom_encoder = 0` rules), **(2)** `(a)+(b)` streaming `ArrowStream` read/write (`2.3x–4.1x` faster than `(d)`, zero disk files, flat `~203 MiB` client RSS), and **(3)** `(c)` CLI stdio `ArrowStream` support (`--input - --output - --input-format arrow_stream`, zero new Rust crates, useful for both ClickHouse `executable` / `ExecutablePool` and Unix pipelines). Confirm order?
2. **Client library for `(a)+(b)`:** Choose between:
   - **Option A (`clickhouse-connect[arrow]`):** Official Apache-2.0 client with HTTP compression, auth/TLS, retries, and ClickHouse Cloud support; user installs `pip install "rheon[clickhouse]"` (requires widening `pyproject.toml` extras in `tests/test_dependency_policy.py`).
   - **Option B (Zero-dep stdlib HTTP + `pyarrow`, or native `polars-arrow` `io_ipc`):** Zero third-party ClickHouse client dependency, accepts a URL + auth/settings (or accepts any `clickhouse-connect` client duck-typed alongside a built-in HTTP helper). Note that accepting a `clickhouse_connect.driver.Client` via duck-typing while also providing a minimal HTTP `ArrowStream` helper supports both without making `clickhouse-connect` mandatory.
3. **Polars-free `rheon.clickhouse` (`PyModelBank` native Arrow input):** Should `rheon.clickhouse` work without `rheon[polars]` installed? If yes, land the native Arrow PyCapsule input path (`docs/ARROW-SOURCES.md` §4 / task 86) on `rheon._rheon.ModelBank` first (zero new crates) so `RecordBatch`es enter `Bank::fit_predict_arrow` directly without `PyDataFrame`.
4. **CI test backend:** Recommend a Linux-only CI job running `clickhouse/clickhouse-server:24.8-alpine` (Apache-2.0) as a service container for end-to-end integration tests, plus a zero-data in-process HTTP `ArrowStream` mock server in the main cross-OS pytest suite — rather than adding `chdb` (`350 MB`, no Windows wheels) to `[dependency-groups] dev`. Confirm?
