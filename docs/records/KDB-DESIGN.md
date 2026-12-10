<!-- kind: record -->
# kdb+ integration (`rheon.kdb`): design, licensing, and baseline measurements

*Status: design record, licensing/Rule 11–12 analysis, and open-source baseline measurements before implementation (PLAN 484, 2026-12-09), on `v2.1.0` (`143eb1f23` + `delegate/2026-12-06`). Zero commercial kdb+/PyKX binaries or dependencies installed; no product code or `pyproject.toml` extras changed; awaits user choices in Section 7.*

This record designs all four routes in PLAN 484 (`(a)` client pull, `(b)` keyed/splayed write-back, `(c)` in-process `2:` dynamic C-API load, and `(d)` Parquet/Arrow/CSV baseline), establishes the licensing and CLAUDE.md Rule 11/12 constraints first, reports measured throughput and bit-identity for `(d)` and a zero-license open kdb+ IPC v3 protocol prototype, and specifies a public-CI-safe test plan complying with hard rule 1.

---

## 1. Licensing, dependency policy, and CLAUDE.md Rules 11–12 (first constraint)

`tests/test_dependency_policy.py` enforces two standing project rules:
1. Package extras are locked (`test_the_package_depends_on_polars_alone`: `{"polars", "numpy"}` today; any new `rheon[kdb]` extra requires user approval).
2. Every test dependency in `[dependency-groups] dev` must carry an OSI-approved open-source license (`test_every_test_library_carries_an_open_licence`, explicitly rejecting metadata containing `"proprietary"` or `"commercial"` via `PARKED`).

| Component | License | Public CI / `dev` allowed? | Static linking (Rule 12) | Notes |
|---|---|---|---|---|
| **kdb+ / `q` engine** (KX Systems) | **Proprietary / Commercial** (free personal/non-commercial evaluation licenses exist, non-redistributable) | **No** | N/A | Cannot be downloaded or bundled in public GitHub Actions or repo. |
| **`pykx`** (`kxsystems/pykx`) | **Dual-licensed:** Apache-2.0 Python source + proprietary `q.so`/`e.so` binaries; PyPI metadata classifier is **`Other/Proprietary License`** | **No** (refused by `test_dependency_policy.py` `PARKED`) | Bundles proprietary `q.so` in wheel | Unlicensed mode allows remote IPC (`pykx.SyncQConnection`) without `k4.lic`, but the wheel itself still carries proprietary metadata/binaries. Can only be supported via optional duck-typing if the user installs `pykx` themselves — never in `dev` or hard deps. |
| **Open kdb+ IPC v3 protocol** (pure Python `socket`+`struct`+`numpy`/`pyarrow`, or pure Rust) | **Apache-2.0** (this repo's own code; zero KX binaries) | **Yes** (Linux, macOS, Windows) | **None** | kdb+'s binary IPC v3 wire format (8-byte header, typed vectors, flip `98`, dict `99`, null sentinels) is publicly documented and implemented cleanly in ~200 lines of Python or Rust. |
| **`qpython`** (Exxeleron) | Apache-2.0 | Legacy / unmaintained | None | Officially in maintenance mode; pure-Python per-element deserialization is slow. A minimal typed-vector IPC v3 client reading contiguous `<i8`/`<f8` buffers straight into NumPy/Arrow is faster and dependency-free. |
| **`KxSystems/kdb` `c/c/k.h` header & `arrowkdb`** | **Apache-2.0** | Yes (header/interface only) | None on Unix (`dynamic_lookup`); Windows needs `q.lib` stub | Used by route `(c)` (`2:` `cdylib`) and by kdb+ users exporting Parquet/Arrow for route `(d)`. |
| **`rheon-kdb` `cdylib` (route `(c)`)** | Apache-2.0 | Build-testable on Linux/macOS without `q` | **Rule 11 & Rule 12 raise required** (Section 4) | New shipped native `cdylib` carrying statically linked `rheon-bank` / `polars = "=0.55.2"` (~50–70 MB); C ABI shim required by kdb+ `2:`. |

---

## 2. Route `(a)` Client pull & Route `(b)` Write-back

### 2.1 Query ordering and date-partitioned HDB streaming (`(a)`)

A kdb+ Historical Database (HDB) stores one directory per trading date (`YYYY.MM.DD/table/`), typically splayed with the parted attribute `` `p#sym `` and time-ordered within each `(date, sym)`. Two subtle q semantics must be handled explicitly:

1. **Avoid `select ... by sym` for streaming:** In q, `select ... by sym` returns a **keyed table of nested lists** (one list per `sym` holding all rows for that day), NOT a flat row-ordered table. The flat chunk query that preserves out-of-sample order per group is:
   ```q
   `sym`time xasc select sym, time, x0, x1, ..., y from ticks where date = 2024.01.02
   ```
   (or directly `select ... from ticks where date = d` when the HDB partition already maintains `` `p#sym `` with monotonic `time` inside every symbol partition, verified by `rheon`'s clock step-back refusal).
2. **Stream date by date across the HDB:** Pulling an entire multi-year HDB in one IPC message materializes the whole table in q server RAM and overruns the 32-bit IPC v3 message length (or 2 GiB compressed frame limit). Iterating `for d in dates:` issues one sync IPC query per trading day (or per `(date, sym_slice)` for huge single days), keeping both q server and Python client memory strictly `O(day_chunk + state)`.
3. **Polars-free boundary:** Just as in `docs/records/CLICKHOUSE-DESIGN.md` §4, making `rheon.kdb` runnable without `rheon[polars]` requires completing the native Arrow PyCapsule input path on `rheon._rheon.ModelBank` (`docs/ARROW-SOURCES.md` §4 / task 86, zero new crates) so decoded Arrow/NumPy buffers cross directly into `Bank::fit_predict_arrow`.

### 2.2 Exact kdb+ IPC v3 <-> Arrow / `rheon` type and null-sentinel mapping

kdb+ uses in-band sentinel values for nulls and a **`2000-01-01T00:00:00Z`** temporal epoch (offset from Unix `1970-01-01` by exactly `10,957` days = `946,684,800,000,000,000` ns):

| kdb+ type (vector code) | Wire representation | kdb+ null / infinity sentinels | Arrow / `rheon` mapping |
|---|---|---|---|
| `symbol` (`11h`) | Null-terminated UTF-8 byte sequence | Empty string `` ` `` (`""`) | `String` / `Utf8View` (group key, session, class label) |
| `timestamp` (`12h`) | Contiguous `<i8` ns since `2000-01-01Z` | `0Np` = `i64::MIN`; `±0Wp` = `±(i64::MAX)` | `Datetime("ns", "UTC")`: add `+946_684_800_000_000_000`, null bitmap on `i64::MIN` (refuse `±0Wp`) |
| `date` (`14h`) | Contiguous `<i4` days since `2000-01-01` | `0Nd` = `i32::MIN`; `±0Wd` = `±i32::MAX` | `Date32`: add `+10_957` days, null bitmap on `i32::MIN` |
| `timespan` (`16h`) | Contiguous `<i8` ns duration | `0Nn` = `i64::MIN` | `Duration("ns")`, null bitmap on `i64::MIN` |
| `float` (`9h`) / `real` (`8h`) | Contiguous `<f8` / `<f4` IEEE-754 | `0n` / `0ne` = IEEE `NaN`; `±0w` = `±inf` | `Float64` / `Float32` (`NumArray`); `NaN` -> null validity mask (matching `rheon`'s `NULL`) |
| `long` (`7h`) / `int` (`6h`) / `short` (`5h`) | Contiguous `<i8` / `<i4` / `<i2` | `0Nj` / `0Ni` / `0Nh` = signed `MIN` | `Int64` / `Int32` / `Int16` with null bitmap on signed `MIN` |
| `boolean` (`1h`) | Contiguous `u8` (`0` / `1`) | None | `Boolean` |
| `table` / `flip` (`98h`) | `0x62 0x00 0x63` + sym col names + generic list (`0h`) of vectors | — | `RecordBatch` / `DataFrame` |
| `keyed table` (`99h`) | `0x63` + key `flip` (`98h`) + value `flip` (`98h`) | — | Used for route `(b)` keyed write-back |

**Note on IPC v3 compression (`compressed == 1`):** kdb+ compresses responses larger than 2 KiB when the remote host is non-local using its simple LZ77-style byte-run algorithm (`uncompress`, ~40 lines of pure Python/Rust). Supporting decompression in the open IPC v3 reader avoids forcing `(-18!)` or disabling compression on remote links.

### 2.3 Route `(b)` Write-back: keyed tables and splayed HDB partitions

- **Keyed table over IPC (`RDB` / tickerplant / in-memory table):** Serialize each prediction chunk's key columns `(sym, time)` as a `flip` (`98h`) and prediction columns `(pred_y, resid_y, weight_sum, withheld_reason)` as a value `flip` (`98h`), paired in a `dict` (`99h`) representing `` `sym`time xkey preds ``, and send via async/sync IPC (`(upsert; `preds; keyed_chunk)`). `withheld_reason` (`dictionary<string_view, uint32>`) normalizes to kdb+ `symbol` (`11h`, `""` for null) and `coef` (`List(Float64)`) maps to a kdb+ generic list (`0h`) of `float` vectors (`9h`) when requested.
- **Splayed / date-partitioned HDB write-back:** **Never write raw splayed binary files from outside `q`**, because splayed tables store enumerated `sym` integer indices referencing a shared HDB `sym` file whose lock only the q HDB writer holds. Instead, either:
  1. Push each day's prediction table over IPC to a q writer handler calling `` .Q.en[hdbDir; tbl] `` and `` `:YYYY.MM.DD/preds/ set ... `` (with `` `p#sym `` re-applied), OR
  2. Write date-partitioned Parquet files and ingest inside q via `arrowkdb` (Apache-2.0) + `.Q.en`.

---

## 3. Measured baseline `(d)` and open IPC v3 prototype `(a)+(b)`

Measured on `AMD EPYC 9B14` (`x86_64`, Linux), strictly capped to `taskset -c 0,1 nice -n 10` (`POLARS_MAX_THREADS=2`, `RHEON_MAX_THREADS=2`, load `1.60`), `rheon 2.1.0` (`--release` wheel and `rheon-cli`), `polars 2.1.0`, `pyarrow 25.0.1`. **Zero commercial kdb+ or PyKX software installed.**

- **Workload:** `5` trading days (`2024.01.02..2024.01.06`, `200,000` ticks/day = `1,000,000` ticks total), `20` symbols (`SYM00..SYM19`), `Datetime("ns", "UTC")` clock `time`, `8` features (`1%` nulls in `x0`), `1` target `y` (`2%` nulls), `ewridge(standardize=True, clock="time", half_life="60s", gap_cap="30s", min_weight=5.0)` (`84,363` B final state, SHA-256 `834f697c...`).

| Route | Input size (MB) | Wall (s) | Throughput (rows/s) | Peak RSS / `VmHWM` (MiB) | Bit-identical & state SHA |
|---|---:|---:|---:|---:|---|
| Oracle: in-memory `rheon.polars` (`1M` rows) | — | `0.443` | `2,255,556` | — | reference (`834f697c...`) |
| **`(d1)` 5-day HDB Parquet loop (`rheon.polars` + `save`/`load` state per day)** | `69.9` | **`0.396`** | **`2,526,131`** | — | **PASS** (`0` bit diffs, exact SHA) |
| **`(d2)` Lazy `pl.scan_parquet(5 days)` -> `rheon.polars` `sink_parquet`** | `69.9` | **`0.504`** | **`1,983,052`** | — | **PASS** (`0` bit diffs, exact SHA) |
| **`(d3a)` `rheon-cli` Parquet (`--output-layout flat`, 2 threads)** | `69.9` | `1.294` | `772,642` | `238.7` | **PASS** (`0` bit diffs, exact SHA) |
| **`(d3b)` `rheon-cli` Arrow IPC File (`--output-layout flat`, 2 threads)** | `91.8` | `1.496` | `668,408` | `266.3` | **PASS** (`0` bit diffs, exact SHA) |
| `(d3c)` `rheon-cli` CSV (`--no-output`, integer-ns clock; see caveats below) | `192.5` (`2.75x`) | `1.047` | `955,054` | `332.0` | `ClockDtype::I64` (not temporal) |
| **`(a)+(b)` Open IPC v3 mock server+client (`1` day = `200k` rows, keyed write-back)** | `16.4` R / `7.4` W | `0.605` | `330,534` | `387.1` (client+srv) | — |
| **`(a)+(b)` Open IPC v3 mock server+client (`5` days = `1M` rows, keyed write-back)** | `82.0` R / `37.2` W | **`1.972`** | **`507,222`** | `513.3` (client+srv) | **PASS** (exact state SHA `834f697c...`) |
| **`(a)+(b)` Open IPC v3 mock server+client (`10` days = `2M` rows, keyed write-back)** | `164.0` R / `74.4` W | **`3.630`** | **`551,002`** | `514.9` (flat `+1.6 MiB`) | — |

Measured findings:

1. **Parquet / Arrow IPC baseline `(d)` is already fast and exact:** Day-by-day HDB Parquet streaming with `save`/`load` between trading days runs at `2.53M rows/s` (`0.396 s`) and lazy multi-day `scan_parquet` -> `sink_parquet` runs at `1.98M rows/s` (`0.504 s`), both bit-for-bit identical to the single-pass oracle (`0` differing bits, identical `84,363`-byte state).
2. **Two concrete CSV baseline caveats measured on `rheon-cli`:**
   - `rheon-cli`'s CSV reader (`LazyCsvReader` defaults, `try_parse_dates = false`) reads ISO-8601 timestamp strings as `String`, refusing temporal `half_life = "60s"` (`half_life is a duration, but clock column "time" is String`). CSV users must export integer nanoseconds (`"j"$time`) and pass numeric `half_life`.
   - `rheon-cli`'s CSV writer refuses specs emitting `List(Float64)` (`coef`), requiring `--no-output` or `coef_every` disabled, and the CSV input file is `2.75x` larger (`192.5 MB` vs `69.9 MB` Parquet). Parquet or Arrow IPC is strictly preferred for `(d)`.
3. **Pure-Python open kdb+ IPC v3 streaming `(a)+(b)` achieves `507k–551k rows/s`** end-to-end (including in-process mock server data generation, kdb+ `2000-01-01` epoch & `0Np`/`0n` null-sentinel decoding, `ModelBank.fit_predict_arrow`, and keyed-table `99h` re-encoding), matching `rheon.polars`'s state SHA-256 byte-for-byte with flat memory (`513.3 -> 514.9 MiB` from `5` days to `10` days). Moving the IPC v3 framing/decoding loop into Rust (`rheon-bank` / `_rheon`) would push throughput near the `~1–2M rows/s` bank ceiling.

---

## 4. Route `(c)`: In-process `2:` dynamic C-API load (Rule 11 & Rule 12 raise)

In kdb+ production tick plants, stateful streaming logic lives inside a real-time subscriber's `upd:{[t;x] ...}` callback, loaded directly into the `q` process via `2:` dynamic load (`f: `rheon_kdb 2: (`rheon_fit_predict; 2)`).

### 4.1 Minimal C-API surface (`crates/rheon-kdb`, `crate-type = ["cdylib"]`)

Built as a thin crate over `rheon-bank` declaring the `KXVER=3` C-API symbols from `KxSystems/kdb`'s `c/c/k.h` (Apache-2.0) as `unsafe extern "C"` imports resolved dynamically from the host `q` process (never linking `c.o` or any static KX library):

| Exported `extern "C"` symbol | q rank | Purpose |
|---|---:|---|
| `rheon_new(K specs_json) -> K` | `1` | Parses `Spec::list_from_json` from a `KC` char vector, builds `rheon_bank::Bank`, stores in a process-local handle table, returns integer slot handle `ki(id)` (or `krr(err)`). |
| `rheon_fit_predict(K handle, K table) -> K` | `2` | Reads kdb+ `XT = 98` flip column vectors directly (applying `2000-01-01` epoch & `0Nj`/`0Np`/`0n` sentinel rules) into `rheon_bank::Batch` / `ArrowChunk`, runs `bank.fit_predict`, returns an `XT = 98` flip of prediction columns (safe directly inside tickerplant `upd`). |
| `rheon_predict(K handle, K table) -> K` | `2` | Read-only scoring (`bank.predict`) without mutating state. |
| `rheon_drain_to(K handle, K clock) -> K` | `2` | Calls `bank.drain_to(clock)` for delayed-label / embargo flushing at end-of-day, returning `kj(released)`. |
| `rheon_save_bytes(K handle) -> K` | `1` | Returns `bank.save_bytes()` as a `KG` byte vector (`0x...`) for q-side checkpointing. |
| `rheon_load_bytes(K bytes, K expected_json) -> K` | `2` | Restores `Bank::load_bytes` from a `KG` byte vector (bit-identical to Python/CLI states) and returns a new handle. |
| `rheon_drop(K handle) -> K` | `1` | Drops the bank and frees its slot (`(K)0` / generic null `::`). |

### 4.2 Critical runtime invariants for `2:`

- **Allocator isolation:** `q` runs its own private slab allocator (`m9` / buddy heap) for `K` objects. `rheon-kdb` MUST use Rust's default system allocator (NOT override global `malloc`/`free` and NOT hook `q`'s allocator), allocate every returned `K` strictly through `q`'s `ktn`/`ki`/`kj`/`kf`/`ks`/`xT`/`xD`, and free intermediate `K` objects with `r0` before returning.
- **No unwind across FFI:** Every `extern "C"` entry point wraps its body in `std::panic::catch_unwind`, turning any panic or `rheon_bank::Error` into a `krr(msg)` q error string (copied via `ss()` so the string lifetime outlives the call).
- **Platform linking:** On Linux (ELF default) and macOS (`-C link-arg=-undefined -C link-arg=dynamic_lookup`), undefined `k.h` symbols resolve cleanly against the hosting `q` binary with zero KX build artifacts. On Windows, MSVC requires KX's `q.lib` import stub at link time (cannot link a Windows `2:` DLL on public CI without obtaining `q.lib`).

### 4.3 Explicit CLAUDE.md Rule 11 and Rule 12 raise

Building route `(c)` requires explicit user sign-off on **two** CLAUDE.md linking rules:
1. **Hard rule 11 ("Prefer the Rust-native way (`dylib` + `-C prefer-dynamic`), not a hand-rolled C shim"):** kdb+'s `2:` operator can ONLY `dlopen` a C ABI `cdylib` matching `k.h`'s `K` struct layout. A hand-rolled `extern "C"` shim is unavoidable for `(c)` (just as in PLAN 534 for .NET).
2. **Hard rule 12 ("Do not add static linking of anything new without raising it first"):** No new third-party C library is statically linked (`k.h` symbols resolve dynamically from `q`), **however** `rheon-kdb` is a **new shipped native `cdylib` artifact** (~50–70 MB) that statically links `rheon-bank` -> `rheon-polars` -> `polars = "=0.55.2"` + `faer` (paralleling the Python wheel and CLI binary). (Note: a Polars-free `cdylib` over `rheon-core` alone would be ~2–5 MB, but `rheon-core` has no multi-group bank, clock, embargo, or spec-JSON plumbing — those live in `rheon-polars`.)

---

## 5. Public-CI-safe open-IPC mock server test plan (hard rule 1 compliant)

To test `rheon.kdb` `(a)+(b)` on every OS (Linux, macOS, Windows) in public GitHub Actions **with zero commercial kdb+/PyKX licenses and zero tracked data files**:

1. **In-process Python kdb+ IPC v3 mock server (`tests/kdb_mock_server.py`):**
   - Implements the exact kdb+ IPC v3 handshake (`user:pass\x03\x00` -> `\x03`), 8-byte little-endian framing, sync (`1`) / async (`0`) / response (`2`) messages, error responses (`-128`), `flip` (`98h`), keyed `dict` (`99h`), all numeric/temporal/symbol vector types (`1h, 5h–9h, 11h, 12h, 14h, 16h`), `2000-01-01` epoch offset, `0Nj`/`0Np`/`0Nd`/`0n` null sentinels, and IPC v3 compression (`compressed == 1`).
   - Generates all test data dynamically from seeded NumPy generators (matching `tests/data.py`, zero files checked into git — CLAUDE.md hard rule 1).
2. **Oracle and invariance test suite (`tests/test_kdb.py`):**
   - **Oracle parity:** Multi-day HDB stream pulled over IPC v3 matches `rheon.polars.ModelBank` to **0 differing IEEE-754 bits** and identical `save_bytes()` across `timestamp` (`12h`), `date` (`14h`), `timespan` (`16h`), `float`/`real`/`long`/`int`/`short` nulls, and `sym` groups.
   - **Keyed write-back round-trip:** Keyed table (`99h`) sent back to mock server decodes with exact column names, keys, predictions, `withheld_reason`, and optional `coef` lists.
   - **Ordering & error handling:** Unordered multi-day/multi-sym reply raises `rheon`'s clock step-back refusal; q error (`-128`) surfaces cleanly with query context; truncated socket/EOF cleans up without hanging.
   - **Chunk invariance & resume:** Pulling 1-day vs 5-day vs sub-day chunks with `save_bytes` / `load_bytes` produces bit-identical predictions and state.
3. **Optional local verification against real `q`:** Document a standalone manual verification script (never run in public CI) for maintainers who hold a personal/commercial KX license to validate wire compatibility against a live `q` process.

---

## 6. Route `(d)` baseline recipe (works today on `v2.1.0`)

With KX's open-source `arrowkdb` (Apache-2.0) or any Parquet writer from kdb+:

```q
/ Export each trading date in (sym, time) order to Parquet
.arrowkdb.pq.writeParquetFromTable[":hdb_export/2024.01.02/ticks.parquet";
    `sym`time xasc select sym, time, x0, x1, x2, x3, x4, x5, x6, x7, y from ticks where date = 2024.01.02; ()!()]
```

```python
# Stream date-by-date through rheon.polars (2.0M–2.5M rows/s measured, bit-identical to single pass)
import polars as pl
from rheon import polars as rp

(
    pl.scan_parquet("hdb_export/*/ticks.parquet")  # sorted date dirs in chronological order
    .rheon.fit_predict([spec], save_state="bank.state", chunk_size=100_000)
    .sink_parquet("preds.parquet")
)
```

---

## 7. Questions for the user before building

1. **Build priority across `(a)–(d)`:** Recommend **(1)** documenting baseline `(d)` (Parquet/Arrow HDB recipe + CSV caveats), **(2)** building `(a)+(b)` over the open kdb+ IPC v3 protocol (OSI-open, zero KX binaries, flat memory, verified `507k–551k rows/s` even in pure Python), and **(3)** deferring `(c)` (`2:` `cdylib`) unless sub-millisecond in-process tickerplant `upd` latency is required. Confirm?
2. **Client transport (`PyKX` vs open IPC v3):** Recommend making the zero-dep open kdb+ IPC v3 client the primary implementation of `rheon.kdb` (Apache-2.0, zero new extras required unless `pyarrow` is desired, passes `tests/test_dependency_policy.py`), and optionally accepting a user-supplied `pykx.SyncQConnection` by duck-typing without ever listing `pykx` in `pyproject.toml` (since PyKX carries PyPI classifier `Other/Proprietary License`). Confirm?
3. **CI licensing policy:** Confirm public CI tests exclusively against the zero-data in-process open IPC v3 mock server (Section 5, Linux/macOS/Windows, hard rule 1 compliant), with **no** licensed kdb+ or PyKX in CI.
4. **CLAUDE.md Rule 11 & Rule 12 sign-off for route `(c)` (`2:` `cdylib`):** If `(c)` is desired, confirm approval for: (i) an `extern "C"` C ABI shim over `rheon-bank` (Rule 11 exception, unavoidable for kdb+ `2:`), (ii) shipping a new `cdylib` artifact carrying statically linked `polars = "=0.55.2"` (Rule 12), and (iii) Linux/macOS-only public CI builds for `(c)` (since Windows linking requires KX's `q.lib`).
