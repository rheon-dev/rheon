<!-- kind: record -->
# .NET wrappers for the model bank (`rheon-ffi` + `Rheon` NuGet): design and Rule 11/12 raise (PLAN 534)

**Status:** Design record and CLAUDE.md Rule 11/12 raise only (2026-12-09).
Per `docs/PLAN.md` task 534, this task is explicitly **deprioritized (planned, not scheduled)** and gated on raising CLAUDE.md hard rules 11 and 12 before any code is written.
Zero product code, Cargo workspace crates, C# projects, or `pyproject.toml` changes are built in this commit.

## 1. Goal and feasibility with free tooling

Task 534 asks whether .NET bindings for `ModelBank` can be built, tested, and packaged without a local Windows development machine or paid Microsoft licenses.

They can:

- **SDK and compiler:** The official .NET SDK (`dotnet` 8 LTS / 9) is free, open-source (**MIT** license), and runs natively on macOS arm64, Linux x86-64/arm64, and Windows x64/arm64.
- **Local development on macOS:** `cargo build -p rheon-ffi` + `dotnet test` compiles and runs the full Rust `cdylib` and C# test suite locally on macOS arm64 with zero paid tools.
- **Windows and Linux verification in CI:** Standard GitHub Actions hosted runners (`windows-latest`, `macos-latest`, `ubuntu-latest`) include the .NET SDK and build/test the native `cdylib` and NuGet packages on all three operating systems with no Windows workstation or Microsoft commercial license.
- **Arrow interoperability in .NET:** The official `Apache.Arrow` NuGet package is **Apache-2.0** licensed and ships `Apache.Arrow.C` (`CArrowSchema`, `CArrowArray`, `CArrowSchemaExporter`/`Importer`, `CArrowArrayExporter`/`Importer`) for zero-copy Arrow C Data Interface transfer.

## 2. Architecture overview

The stack has two thin layers over the existing `crates/rheon-bank` crate (`rheon_polars::Bank` + `rheon_polars::Spec` + `polars_arrow` C Data Interface):

```
C# caller (RecordBatch / Apache.Arrow)
   │  CArrowSchemaExporter / CArrowArrayExporter (zero-copy C Data Interface)
   ▼
Rheon (.NET managed package, Apache-2.0, net8.0+)
   │  [LibraryImport] source-generated P/Invoke + SafeHandle + ReaderWriterLockSlim
   ▼
rheon-ffi (Rust crate-type = ["cdylib"], C ABI shim)
   │  import_field_from_c + std::ptr::replace(..., ArrowArray::empty()) + import_array_from_c
   │  rheon_bank::Bank + rheon_bank::arrow::export_to_c
   ▼
rheon-bank -> rheon-polars -> rheon-core (SCHEMA_VERSION = 72)
```

Why over `rheon-bank` / `rheon-polars` rather than `rheon-core` directly:

- `rheon-core` (`OnlineModel`) has no spec parser, no multi-spec bank, no per-group routing, no clock arithmetic (`Datetime`/`Date`/`Duration`/sessions/gaps/step-backs), no embargo/formula target handling, and no bank state envelope (`SCHEMA_VERSION = 72`).
- Wrapping `rheon-bank` guarantees **bit-for-bit prediction identity** and **byte-for-byte state interchange** with Python `ModelBank` and `rheon-cli` without duplicating any bank plumbing in C#.

## 3. Minimal C ABI surface (`crates/rheon-ffi`)

`crates/rheon-ffi` is a separate workspace crate (`crate-type = ["cdylib"]`, `publish = false`) so `crates/rheon-bank` remains a pure Rust `rlib` with no `unsafe` FFI surface of its own.
All symbols use `extern "C"` with an explicit `rheon_` prefix and a C header (`rheon_ffi.h`) generated or verified against the Rust signatures.

### 3.1 Opaque handle, versioning, and error ABI

Every fallible entry point returns an `int32_t` status code (`RheonStatus`) and optionally populates an out-parameter `RheonError* err` when non-null:

```c
typedef struct RheonBank RheonBank;

typedef enum RheonStatus {
    RHEON_OK                    = 0,
    RHEON_ERR_COLUMN_NOT_FOUND  = 1,  /* rheon_bank::ErrorKind::ColumnNotFound */
    RHEON_ERR_WRONG_TYPE        = 2,  /* rheon_bank::ErrorKind::WrongType      */
    RHEON_ERR_SHAPE             = 3,  /* rheon_bank::ErrorKind::Shape          */
    RHEON_ERR_DUPLICATE         = 4,  /* rheon_bank::ErrorKind::Duplicate      */
    RHEON_ERR_SPEC              = 5,  /* rheon_bank::ErrorKind::Spec           */
    RHEON_ERR_STATE             = 6,  /* rheon_bank::ErrorKind::State          */
    RHEON_ERR_ARGUMENT          = 7,  /* rheon_bank::ErrorKind::Argument       */
    RHEON_ERR_REFUSED           = 8,  /* rheon_bank::ErrorKind::Refused        */
    RHEON_ERR_IO                = 9,  /* rheon_bank::ErrorKind::Io             */
    RHEON_ERR_NULL_POINTER      = 10, /* invalid NULL argument across FFI      */
    RHEON_ERR_UTF8              = 11, /* invalid UTF-8 input slice             */
    RHEON_ERR_BUFFER_TOO_SMALL  = 12, /* out_schemas/out_arrays len < n_specs  */
    RHEON_ERR_PANIC             = 13  /* caught Rust panic at FFI boundary     */
} RheonStatus;

typedef struct RheonError {
    int32_t  code;
    uint8_t* msg_utf8; /* Rust-allocated UTF-8 bytes (not NUL-terminated); NULL if code == 0 */
    size_t   msg_len;
} RheonError;

typedef struct RheonBytes {
    uint8_t* ptr;      /* Rust-allocated buffer; freed only via rheon_bytes_free */
    size_t   len;
} RheonBytes;

uint32_t rheon_abi_version(void);     /* starts at 1; checked by C# on module load */
uint32_t rheon_schema_version(void);  /* returns rheon_core::SCHEMA_VERSION (72)   */
void     rheon_error_free(RheonError* err);
void     rheon_bytes_free(RheonBytes bytes);
```

- **No unwinding across FFI:** Every `extern "C"` function wraps its body in `std::panic::catch_unwind(AssertUnwindSafe(...))`. A caught panic returns `RHEON_ERR_PANIC` with the panic payload text in `RheonError.msg_utf8` instead of aborting or unwinding into the CLR.
- **No static thread-local error leak:** Passing `RheonError*` explicitly on the stack avoids thread-local lifetime hazards when .NET `async`/`await` resumes on a different ThreadPool thread.

### 3.2 Bank creation, JSON specs, and state persistence

Spec construction reuses `rheon_bank::Spec::list_from_json`, which accepts either a single spec JSON object or a JSON array of specs and already normalizes bare `Infinity` / `-Infinity` tokens:

```c
/* Creation and destruction */
int32_t rheon_bank_new(
    const uint8_t* specs_json, size_t specs_json_len,
    RheonBank** out_bank, RheonError* err);
void    rheon_bank_free(RheonBank* bank); /* safe on NULL */

/* State persistence (byte-for-byte compatible with Python ModelBank and rheon-cli) */
int32_t rheon_bank_save_bytes(
    const RheonBank* bank, RheonBytes* out_bytes, RheonError* err);
int32_t rheon_bank_load_bytes(
    const uint8_t* state_bytes, size_t state_len,
    const uint8_t* expected_specs_json, size_t expected_specs_len, /* NULL/0 = any */
    RheonBank** out_bank, RheonError* err);
int32_t rheon_bank_save_file(
    const RheonBank* bank, const uint8_t* path_utf8, size_t path_len,
    RheonError* err); /* atomic durable save via rheon_bank::Bank::save */
int32_t rheon_bank_load_file(
    const uint8_t* path_utf8, size_t path_len,
    const uint8_t* expected_specs_json, size_t expected_specs_len,
    RheonBank** out_bank, RheonError* err);
```

### 3.3 Arrow C Data Interface batch feed and prediction export

Input batches cross as one Arrow C Data Interface `StructArray` (`+s` format string, which is the exact layout `Apache.Arrow.C.CArrowArrayExporter.ExportRecordBatch` and `CArrowSchemaExporter.ExportSchema` emit for a `RecordBatch`).
Output predictions cross as one `(ArrowSchema, ArrowArray)` pair per spec, in spec order, matching `rheon_bank::arrow::export_to_c`:

```c
typedef enum RheonArrowExportCompat {
    /* Emit rheon-polars native Arrow types (Dictionary<UInt32, Utf8View>, LargeList<Float64>). */
    RHEON_ARROW_COMPAT_NATIVE = 0,
    /* Normalize Utf8View dictionaries to Dictionary<Int32, Utf8> and LargeList to List<Float64>
       if the host Arrow consumer does not implement view or large-list C Data Interface import. */
    RHEON_ARROW_COMPAT_LEGACY = 1
} RheonArrowExportCompat;

int32_t rheon_bank_fit_predict_arrow(
    RheonBank* bank,
    const struct ArrowSchema* in_schema,
    struct ArrowArray* in_array,
    uint64_t row_base,
    uint32_t export_compat,
    struct ArrowSchema* out_schemas, /* caller-allocated array of length out_len */
    struct ArrowArray* out_arrays,   /* caller-allocated array of length out_len */
    size_t out_len,                  /* must be >= rheon_bank_spec_count(bank)   */
    RheonError* err);

int32_t rheon_bank_predict_arrow(
    const RheonBank* bank,
    const struct ArrowSchema* in_schema,
    struct ArrowArray* in_array,
    uint64_t row_base,
    uint32_t export_compat,
    struct ArrowSchema* out_schemas,
    struct ArrowArray* out_arrays,
    size_t out_len,
    RheonError* err);

int32_t rheon_bank_fit_arrow(
    RheonBank* bank,
    const struct ArrowSchema* in_schema,
    struct ArrowArray* in_array,
    uint64_t row_base,
    RheonError* err);
```

#### Input import mechanics (proved on pinned `polars-arrow = "=0.55.2"`)

`crates/rheon-polars/tests/arrow_capsule_import.rs` already verifies the exact consumer obligation on the workspace's pinned `polars-arrow = "=0.55.2"`:

1. Read `in_schema` by reference with `polars_arrow::ffi::import_field_from_c(in_schema)`. The schema is copied into a Rust `Field` and stays live for the caller to release.
2. Move `in_array` out while marking the producer's slot released in one public call:
   `let owned = unsafe { std::ptr::replace(in_array, ArrowArray::empty()) };`
   then call `polars_arrow::ffi::import_array_from_c(owned, field.dtype)`.
   Because `in_array->release` is now `NULL`, the caller's `finally` cleanup is a safe no-op and Rust's `Drop` invokes the C# release callback exactly once (zero double-free, zero leak).
3. Downcast to `StructArray`, wrap each child array into a Polars `Series` via `Series::from_arrow`, build a `DataFrame` (zero-copy for primitive numeric, boolean, and timestamp buffers), and call `rheon_polars::chunk_from_frame_rows(&df, specs, InputRows::from_base(row_base))`.
   Routing through `chunk_from_frame_rows` rather than building `ArrowCol` by hand preserves **zoned `Datetime(unit, tz)` metadata**, exact column role coercion, and byte-identical refusal messages across Python, Rust, and .NET.

#### Output export mechanics and Arrow C Data Interface type caveats

- Each spec's output `StructArray` is exported via `rheon_bank::arrow::export_to_c(spec_name, array)` and written into `out_schemas[i]` and `out_arrays[i]`.
- Each exported `ArrowSchema` and `ArrowArray` carries a release callback compiled into `rheon-ffi`, so when C# disposes the imported array (or frees an unused slot), Rust's own allocator frees the buffers.
- If an error occurs partway through exporting specs, `rheon-ffi` releases any already-populated slots and zeros `out_schemas[0..out_len]` / `out_arrays[0..out_len]` before returning the error status.
- **Arrow type compatibility caveat (observed empirically in task 483):** `rheon-polars` emits `withheld_reason` as `Dictionary(UInt32, Utf8View)` (format `I` with dictionary format `vu`) and `coef` as `LargeList<Float64>` (format `+L`). Before shipping `RHEON_ARROW_COMPAT_NATIVE` as the default for .NET, CI must verify that the pinned `Apache.Arrow` NuGet `CArrowSchemaImporter` / `CArrowArrayImporter` accepts both `Dictionary(UInt32, Utf8View)` and `LargeList<Float64>`. Providing `RHEON_ARROW_COMPAT_LEGACY` (casting `withheld_reason` to `Dictionary(Int32, Utf8)` and `coef` to `List<Float64>` when batch values fit 32-bit offsets) isolates .NET consumers from upstream `Apache.Arrow` C Data Interface gaps without altering any floating-point value or bank state.

### 3.4 Control, draining, and inspection calls

```c
size_t   rheon_bank_spec_count(const RheonBank* bank);
uint64_t rheon_bank_rows_fed(const RheonBank* bank);
uint64_t rheon_bank_total_bytes(const RheonBank* bank);
uint8_t  rheon_bank_is_broken(const RheonBank* bank); /* 0 or 1 */

int32_t  rheon_bank_specs_json(const RheonBank* bank, RheonBytes* out_json, RheonError* err);
int32_t  rheon_bank_groups_json(const RheonBank* bank, RheonBytes* out_json, RheonError* err);
int32_t  rheon_bank_solve_failures_json(const RheonBank* bank, RheonBytes* out_json, RheonError* err);
int32_t  rheon_bank_take_notices_json(RheonBank* bank, RheonBytes* out_json, RheonError* err);

int32_t  rheon_bank_drain_to_f64(RheonBank* bank, double clock, uint64_t* out_released, RheonError* err);
int32_t  rheon_bank_drain_to_i64(RheonBank* bank, int64_t clock, uint64_t* out_released, RheonError* err);
int32_t  rheon_bank_drain_to_ns(RheonBank* bank, int64_t nanos_utc, uint64_t* out_released, RheonError* err);

int32_t  rheon_bank_drop_groups_json(
    RheonBank* bank,
    const uint8_t* keys_json, size_t keys_len, /* JSON array of string | null */
    int64_t spec_index,                        /* -1 for all specs, else 0..n_specs-1 */
    size_t* out_dropped, RheonError* err);

int32_t  rheon_bank_set_threads(RheonBank* bank, size_t threads, RheonError* err); /* 0 = shared pool */
int32_t  rheon_bank_set_max_total_bytes(RheonBank* bank, double cap_bytes, RheonError* err); /* <=0 = default, +inf = unbounded */
```

Using UTF-8 JSON for infrequent metadata calls (`specs`, `groups`, `solve_failures`, `take_notices`, `drop_groups`) keeps the C ABI small (~22 symbols total), eliminates hand-rolled C struct arrays and ABI layout fragility, and leaves the hot path (`fit_predict_arrow` / `predict_arrow` / `fit_arrow` / `save_bytes` / `load_bytes`) completely zero-copy over Arrow and raw bytes.

### 3.5 Lifetime, threading, and allocator contract

- **Ownership & drop:** Every pointer/buffer allocated by Rust (`RheonBank*`, `RheonError.msg_utf8`, `RheonBytes.ptr`, and Arrow export buffers via `release`) MUST be freed by Rust (`rheon_bank_free`, `rheon_error_free`, `rheon_bytes_free`, or the Arrow `release` callback). The host never calls `free()` / `Marshal.FreeHGlobal()` on Rust memory, and Rust never frees .NET memory except through the Arrow `in_array->release` callback.
- **Thread safety:** `rheon_bank::Bank` is `Send + Sync` for shared `&Bank` reads (`predict`, `save_bytes`, `rows_fed`, `total_bytes`, `is_broken`, `groups`), while mutating calls (`fit_predict`, `fit`, `drain_to`, `drop_groups`, `set_threads`, `set_max_total_bytes`, `take_notices`) require exclusive `&mut Bank`. The C# wrapper enforces this with a `ReaderWriterLockSlim` around a `SafeHandle`: concurrent `Predict` calls run in parallel under read locks; `FitPredict`/`Fit`/`Dispose` acquire the write lock, making data races and use-after-free impossible from safe C# code.
- **Allocator in a host-loaded `cdylib`:**
  - Unlike `rheon-py`, a .NET host has no `py-polars`, so `rheon-ffi` MUST NOT use `PolarsAllocator`.
  - Unlike `rheon-cli` (a standalone executable using `tikv-jemallocator` on Unix and `mimalloc` on Windows), `rheon-ffi` is dynamically loaded (`dlopen` / `LoadLibrary`) into an existing CLR process. Using `std::alloc::System` inside `rheon-ffi` links zero extra C allocator code (Rule 12), avoids Linux `dlopen` static-TLS slot exhaustion issues known to occur with `tikv-jemallocator` in dynamically loaded shared libraries, and keeps every Rust allocation cleanly isolated behind Rust's free functions and Arrow release callbacks.
- **Windows x86-64 `faer` thread packing memory (`Cargo.toml`):** On x86-64 Windows (including `windows-latest` CI runners), `faer`'s `private-gemm-x86` kernel commits a packing slab of `2 * L3` per worker thread (~960 MiB per thread on GitHub Windows runners). The C# wrapper exposes `SetThreads(int?)` directly and Windows CI tests should cap threads explicitly (e.g. `1` or `2`) when running parallel xUnit collections.

## 4. C# `P/Invoke` wrapper and NuGet packaging

### 4.1 Managed package (`Rheon`, Apache-2.0)

- **Target frameworks:** `net8.0` (current LTS through November 2026) and `net9.0` (or `net8.0` alone; `net8.0` libraries run forward-compatibly on .NET 9/10).
- **Source-generated P/Invoke:** Use `[LibraryImport("rheon_ffi")]` (available since .NET 7) instead of legacy `[DllImport]` — zero runtime IL stub emission, explicit marshaling, lower call overhead, and NativeAOT compatibility.
- **Managed API surface:**
  - `sealed class ModelBank : IDisposable` wrapping `RheonBankSafeHandle : SafeHandleZeroOrMinusOneIsInvalid` + `ReaderWriterLockSlim`.
  - Static factories: `ModelBank.Create(string specsJson)`, `ModelBank.LoadBytes(ReadOnlySpan<byte> bytes, string? expectedSpecsJson = null)`, `ModelBank.Load(string path, string? expectedSpecsJson = null)`.
  - Typed spec builders can wait for a second slice; slice 1 accepts JSON strings (compatible with `json.dumps(rheon.spec.*)` and C# `System.Text.Json` records) so all 30+ model kinds work immediately without duplicating spec validation.
  - Batch execution:
    - `IReadOnlyDictionary<string, StructArray> FitPredict(RecordBatch batch, ulong rowBase = 0)`
    - `IReadOnlyDictionary<string, StructArray> Predict(RecordBatch batch, ulong rowBase = 0)`
    - `void Fit(RecordBatch batch, ulong rowBase = 0)`
  - Lifecycle: `byte[] SaveBytes()`, `void Save(string path)`, `ulong DrainTo(double | long | DateTimeOffset)`, `int DropGroups(...)`, `void SetThreads(int? threads)`, `void SetMaxTotalBytes(double? capBytes)`, `IReadOnlyList<string> TakeNotices()`, `RowsFed`, `TotalBytes`, `IsBroken`.
  - Typed exceptions mapped from `RheonStatus`: `RheonColumnNotFoundException`, `RheonWrongTypeException`, `RheonSpecException`, `RheonStateException`, `RheonRefusedException`, `RheonIoException`, all inheriting `RheonException : Exception` with the exact Rust message preserved.
  - **Dependency policy:** Managed dependency is ONLY `Apache.Arrow` (`Apache-2.0`). Zero proprietary, GPL, or LGPL NuGet packages.

### 4.2 Native binary sizing and NuGet RID layout

Measured native binary sizes in this repository (`docs/records/LINKING.md` and local release builds):

| Artifact | Platform | Uncompressed size | Compressed archive | Notes |
|---|---|---|---|---|
| `rheon-py` wheel `.so` (`LINKING.md`) | macOS arm64 | `77.3 MB` | `27.0 MB` (`.whl`) | Includes PyO3 + `polars = "=0.55.2"` + `faer` |
| `rheon-cli` binary (`LINKING.md`) | macOS arm64 | `65.4 MB` | — | Includes `polars-io` (Parquet/IPC/CSV) + `clap` |
| `rheon-cli` binary (this machine) | Linux x86-64 | `88 MiB` | — | Local release build (`target/release/rheon`) |
| Projected `rheon-ffi` `cdylib` (`strip = "symbols"`) | per RID | `~55–75 MB` | `~20–27 MB` (`.nupkg`) | `rheon-bank` + `polars = "=0.55.2"` + `faer`; no PyO3, no `polars-io` |

NuGet.org enforces a **250 MB maximum package size**.
Bundling four or five RIDs into one fat `Rheon.nupkg` would total ~90–130 MB compressed per download (forcing every Windows developer to download macOS and Linux binaries) and would risk breaching NuGet's 250 MB ceiling as RIDs or dependencies grow.

**Recommended NuGet layout (standard .NET native pattern, matching `SkiaSharp` / `DuckDB.NET` / `Microsoft.ML.OnnxRuntime`):**

1. `Rheon` (pure managed package, `< 200 KB`): contains `lib/net8.0/Rheon.dll` and declares optional/transitive dependencies on the native RID packages (or a `Rheon.Runtime` metapackage).
2. Per-RID native packages, each ~20–27 MB compressed:
   - `Rheon.Native.win-x64` -> `runtimes/win-x64/native/rheon_ffi.dll`
   - `Rheon.Native.osx-arm64` -> `runtimes/osx-arm64/native/librheon_ffi.dylib`
   - `Rheon.Native.linux-x64` -> `runtimes/linux-x64/native/librheon_ffi.so`
   - `Rheon.Native.linux-arm64` -> `runtimes/linux-arm64/native/librheon_ffi.so`
   (Optional later: `win-arm64` once GitHub Actions `windows-11-arm` runners are added to the release matrix.)
3. .NET's `NativeLibrary` probing resolves `runtimes/<rid>/native/` automatically on `dotnet run`, `dotnet test`, and `dotnet publish -r <rid>` with zero manual `DllImportResolver` configuration needed in normal builds.

## 5. CI matrix and parity test plan (hard rule 1 compliant)

Zero data files are committed to the repository (CLAUDE.md hard rule 1). All .NET tests generate deterministic streams in code or exchange in-memory state bytes with Python in CI.

| CI runner | Cost / license | Rust target | .NET RID | What runs |
|---|---|---|---|---|
| `macos-latest` (arm64) | Free GitHub Actions + MIT `.NET SDK` | `aarch64-apple-darwin` | `osx-arm64` | `cargo test -p rheon-ffi` + `dotnet test` + Python↔C# cross-parity |
| `windows-latest` (x64) | Free GitHub Actions + MIT `.NET SDK` | `x86_64-pc-windows-msvc` | `win-x64` | `cargo test -p rheon-ffi` + `dotnet test` (with `SetThreads(2)`) + Python↔C# cross-parity |
| `ubuntu-latest` (x64) | Free GitHub Actions + MIT `.NET SDK` | `x86_64-unknown-linux-gnu` | `linux-x64` | `cargo test -p rheon-ffi` + `dotnet test` + Python↔C# cross-parity + leak checks |

Required test suites before any `.NET` release:

1. **Cross-language oracle & state continuation:** Run a Python helper script in CI to generate deterministic synthetic streams (`ewridge`, `kalman`, `huber`, `ew_cov`, `ew_class`, `garch`, `hawkes`, `tdigest`, grouped + zoned `Datetime("ns", "UTC")` clock + `embargo` + `weight=0`), emit reference predictions and mid-stream `save_bytes`, and assert in C# that:
   - Full C# run matches Python reference `pred`/`resid`/`weight_sum`/`withheld_reason` **bit-for-bit** (exact `BitConverter.DoubleToInt64Bits`, respecting platform `libm` rules where applicable).
   - Python half-1 `save_bytes` -> C# `LoadBytes` -> C# half-2 produces **bit-identical** predictions and **byte-identical** final `save_bytes` (and reverse: C# half-1 -> Python half-2).
2. **Chunk invariance across C ABI:** Feeding the same stream as 1 batch, 7-row batches, and 1-row batches produces bit-identical outputs and final state bytes.
3. **Save/load & atomic file checkpointing:** Round-trip `SaveBytes`/`LoadBytes` and `Save`/`Load` mid-stream, including Windows rename-while-held behavior and `expectedSpecsJson` mismatch refusal (`RHEON_ERR_STATE`).
4. **Error-code & safety tests:** Every `RheonStatus` code triggered and asserted (missing column, wrong dtype, backward clock, negative weight, invalid JSON, broken bank refusal, null pointer, undersized output buffer); concurrent `Predict` reads + `Dispose` under `Task.WhenAll`; Rust-side Arrow release counter verifying 0 leaked `ArrowArray` / `ArrowSchema` exports across normal runs and error paths.

## 6. Explicit CLAUDE.md Rule 11 and Rule 12 raise

Building task 534 requires explicit user sign-off on two hard rules in `CLAUDE.md`:

### Rule 11 raise (hand-rolled C ABI shim vs Rust-native linking)

- **Rule 11:** *"Prefer the Rust-native way to connect Rust components. That is `crate-type = "dylib"` plus `-C prefer-dynamic`, not a hand-rolled C shim."*
- **Why an exception is unavoidable here:** The .NET CLR (`P/Invoke` / `[LibraryImport]`) can only load a native shared library exporting a C ABI (`cdylib`). It cannot link a Rust `dylib` (which has no stable ABI and requires matching `rustc` + `libstd`).
- **Mitigation:** Keep the C shim minimal (~22 functions in an isolated `crates/rheon-ffi` crate), pass bulk columnar data solely through the standardized Arrow C Data Interface (`ArrowSchema`/`ArrowArray`), pass metadata as JSON strings, and keep `crates/rheon-bank` completely untouched as a pure Rust `rlib`. Note that a clean `rheon-ffi` C ABI could also serve non-Rust hosts beyond .NET (C/C++, Go cgo, Java FFM, Julia, or the `kdb+` `2:` shared-library path in task 484 route `(c)`).

### Rule 12 raise (new shipped native artifact carrying statically linked Polars)

- **Rule 12:** *"Do not add static linking of anything new without raising it first. If a change would statically link a library that is not already linked, stop and ask."*
- **What changes:**
  - **No new third-party static library is introduced.** `rheon-ffi` links the exact same workspace crates already statically linked into `rheon-py` and `rheon-cli` (`polars = "=0.55.2"`, `polars-arrow = "=0.55.2"`, `faer`, `rmp-serde`, `serde_json`), and uses `std::alloc::System` so no new C allocator is linked.
  - **A new shipped artifact IS introduced:** one `~55–75 MB` uncompressed (`~20–27 MB` compressed) `cdylib` per supported RID carrying statically linked Polars, published on NuGet alongside the Python wheel and CLI binary.
  - **Additional Arrow FFI maintenance surface:** Both input and output cross the Arrow C Data Interface with a second Arrow implementation (`Apache.Arrow` .NET), requiring ongoing compatibility testing for `Utf8View` dictionaries (`withheld_reason`) and `LargeList` (`coef`) as `polars-arrow` and `Apache.Arrow` evolve.
  - **CI & release cost:** Adds `cargo build --release -p rheon-ffi` + `dotnet pack/test` across macOS arm64, Windows x64, and Linux x64/arm64 to the release workflow (comparable to the existing `rheon-cli` release builds).
- **Smaller-binary alternative (rejected for full `ModelBank` parity):** Exposing only `rheon-core` (`OnlineModel`) without `rheon-polars` would shrink the `cdylib` to `~2–5 MB`, but would omit specs, group routing, clocks, sessions, embargo, formula targets, state envelopes, and Arrow batch execution — forcing all bank logic to be re-implemented and kept bit-exact in C#.

## 7. Open decisions for the user (when un-deprioritized)

1. **Schedule:** Keep task 534 deprioritized (current status), or schedule slice 1 (C ABI `rheon-ffi` + `Rheon` C# package over JSON specs and `Apache.Arrow` `RecordBatch`)?
2. **Rule 11 & Rule 12 sign-off:** Approve adding `crates/rheon-ffi` (`cdylib` C ABI shim carrying statically linked `polars = "=0.55.2"` with `std::alloc::System`) and the extra Arrow C Data Interface boundary?
3. **C ABI scope:** Keep `rheon-ffi` internal to the .NET NuGet packages, or treat it as rheon's general C ABI (reusable for C/C++, Go, Java FFM, Julia, and potentially task 484 route `(c)` `kdb+` `2:`)?
4. **NuGet packaging & RID matrix:** Confirm split `Rheon` + `Rheon.Native.<rid>` packages (recommended to stay well under NuGet's 250 MB cap) covering `win-x64`, `osx-arm64`, `linux-x64`, and `linux-arm64`, targeting `net8.0` LTS minimum.
5. **Arrow export compatibility default:** Confirm whether `RHEON_ARROW_COMPAT_LEGACY` (`Dictionary(Int32, Utf8)` + `List<Float64>`) should be used automatically if pinned `Apache.Arrow` .NET lacks `Utf8View`/`LargeList` C Data Interface import.
