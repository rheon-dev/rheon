<!-- kind: explanation -->
# Polars interfaces

Upgrading Polars underneath rheon touches four cross-language boundaries, and three of them carry no stability promise from Polars. This guide explains why the rheon wheel embeds its own Rust Polars, what crosses each boundary, how version breaks surface, and why rheon requires `polars>=1.37.0,<3`.

**Treat an occasional break on a new Polars release as expected maintenance.** Three of rheon's four interfaces into Polars are internal or marked unstable by Polars. Those three include both data-streaming paths: `ModelBank` and the IO plugin (`register_io_source`, the Polars hook letting a Python generator act as a lazy source) behind `lf.rheon.fit_predict`. After upgrading Polars, test a `ModelBank` call first, then an `lf.rheon.fit_predict` query. Supported Polars versions are verified empirically run by run ([Versions and the Polars pin](../VERSIONS.md#where-the-suite-has-passed)), rather than guaranteed by Polars upstream.

## Why the library carries its own Polars

**The rheon wheel bundles its own pinned Rust `polars` crate and shares one process with your installed `py-polars`.** Data moves across the boundary exclusively through [the four interfaces](#the-four-interfaces), allowing your installed `py-polars` to vary across the supported range while the embedded Rust `polars` stays fixed ([What is pinned](../VERSIONS.md#what-is-pinned)):

```text
  Python process (installed py-polars: >=1.37.0,<3)
     │                                       ▲
     │  Arrow C Data Interface               │  PolarsAllocator capsule
     │  (SeriesExport + release callback)    │  (polars.polars._allocator)
     ▼                                       │
  rheon Rust wheel (pinned Rust polars + rheon-polars engine)
```

**Two copies of Polars coexist safely because zero Rust objects cross the boundary.** Columns transfer over the Arrow C Data Interface using `SeriesExport`, a `#[repr(C)]` struct containing `ArrowSchema` and `ArrowArray` pointers. No Rust `DataFrame`, `Drop` implementation, or raw buffer ownership crosses between binaries. Instead, every `SeriesExport` includes a `release` callback pointing back into the producing binary, so each side frees its buffers with its own allocator. Using `polars-ffi` 0.55.2's `import_series` (via Arrow's `import_array`), 300 round trips of 5,000-row frames plus 50 outputs retained past their inputs completed cleanly on 2026-08-31.

**Both sides intentionally share one memory allocator.** Using `pyo3-polars`'s `PolarsAllocator`, rheon routes its allocations through `py-polars`'s allocator exposed by the `polars.polars._allocator` capsule — the standard pattern from Polars' own compiled-extension template:

```rust
use pyo3_polars::PolarsAllocator;
#[global_allocator]
static ALLOC: PolarsAllocator = PolarsAllocator::new();
```

Sharing one heap keeps allocation coherent and beats running two independent heaps: benchmarked on 2026-08-31, it boosted throughput by 43% at 5 features, 16% at 20 features, and 5% at 50 features.

**The allocator capsule is fragile because lookup failures are silent.** Strictly speaking, `polars.polars` is an attribute on the `polars` package pointing to the runtime module (on 2026-08-31, `_polars_runtime_32._polars_runtime`), not an importable module. Lookup succeeds only because `PyCapsule_Import` walks dotted paths by importing and reading attributes. If Polars renames that path, `PolarsAllocator` falls back silently to the system allocator with no error — costing up to 43% throughput. For that reason, `tests/test_scaffold.py` explicitly verifies the capsule lookup path.

**Dynamic linking against the user's Polars binary is impossible because Rust has no stable ABI.** Every Rust symbol name embeds a hash of the compiler version, crate version, feature flags, and full dependency graph. Furthermore, `py-polars` exports only Python entry points, not Polars Rust symbols. Binding directly to Rust symbols would require an identical compiler and dependency graph to the user's `py-polars` wheel and would break on every patch release or compiler bump. Rust's `dylib` crate type works only between binaries compiled together from the same graph — never across separately published wheels. Every runtime boundary therefore crosses at the C ABI level: Arrow `release` callbacks and the allocator capsule.

## The four interfaces

Each cross-language boundary carries only the stability guarantee documented by Polars, `pyo3-polars`, or Apache Arrow:

| interface | used by | upstream promise | failure mode |
|---|---|---|---|
| `pyo3-polars` extension types | `ModelBank` | none beyond matching the latest Polars ("provided for convenience") | clean `AttributeError` before moving any data |
| IO plugin (`polars.io.plugins.register_io_source`) | `lf.rheon.fit_predict`, `lf.rheon.predict`, lazy `with_windows`, lazy `refresh_time` | none: documented, but marked `@unstable` (warns under `POLARS_WARN_UNSTABLE`) with partly unwritten pushdown semantics | wrong row count rather than a crash |
| JSON expression serialization (`expr.meta.serialize(format="json")`) | window formulas parsed into rheon's AST | none: explicitly unstable across versions (observed unchanged between 1.34.0 and 1.44.2) | unknown-node error when parsing the formula |
| Arrow PyCapsule interface | [`fit_predict_arrow` and `predict_arrow`](../how-to/hand-the-output-to-arrow.md) | stable Arrow specification consumed by `py-polars` and `pyarrow` (output side only; input remains a Polars frame) | Arrow-level incompatibility rather than Polars |

## How a break shows

**In `ModelBank`, an interface mismatch raises `AttributeError` cleanly before processing any row.** Data crosses the Arrow C Data Interface through two private `py-polars` methods, `_export` and `_import`, so a Polars build lacking them fails immediately without crashing. Requiring `PySeries._export` is why `ModelBank` alone requires `py-polars` 1.28.1 or newer.

**In the IO plugin, a break manifests as a wrong row count because pushdown rules are partly unwritten.** Polars passes projected columns, filter predicates, and row limits (from `select`, `filter`, and `head`) into a Python IO source and skips re-applying them afterward. The source must enforce all three itself (`python/rheon/_frame.py`, plus `python/rheon/stream.py` for `with_windows` and `refresh_time`). To catch silent regressions, `tests/test_frame.py` verifies all three pushdowns in both orders, and weekly CI tests the latest Polars release.

**Expression JSON is parsed defensively because its schema is unstable.** When accepting a window formula under the caller's Polars build, rheon reads only seven known node kinds and rejects any unknown node upfront. Python and Rust then reconstruct expressions strictly through public Polars builders (`python/rheon/_formula.py`).

## Why the range is 1.37.0 to 3

**The minimum version is 1.37.0 — the first `py-polars` release where `LazyFrame.collect_batches` applies backpressure to slow consumers.** Every streaming reader in rheon pulls chunks via `collect_batches`. Introduced in 1.34.0, earlier releases decoded Parquet files faster than a model could consume them and buffered all unread chunks in RAM. On 2026-10-12, we scanned a 1 GB Parquet file (6,000,000 rows × 21 doubles in 100,000-row blocks) in 65,536-row chunks with a 0.5 ms pause per chunk at `POLARS_MAX_THREADS=4`. Peak RSS over baseline (sampled every 2 ms) dropped dramatically once backpressure landed:

| `py-polars` | peak memory |
|---|---:|
| 1.34.0 | 1,586 MB |
| 1.36.1 | 1,591 MB |
| 1.37.0 | 329 MB |
| 1.37.1 | 328 MB |
| 2.0.0 | 169 MB |

**Because every model runs slower than Parquet decoding, Polars 1.34.0 to 1.36.1 buffered the entire file ahead of the bank.** Streaming `lf.rheon.fit_predict` to disk over that same file peaked at 1,768 MB on 1.34.0, 920 MB on 1.37.1, and 632 MB on 2.0.0. An internal gradient-boosted-tree helper peaked at 2.3 GB on 1.34.0 and 1.36.1. Because bounded-memory streaming fails below 1.37.0, the package pins `>=1.37.0`. Even on 1.37.0+, inserting steps like `with_columns` between a scan and the bank still triggers multi-block read-ahead ([Chunk invariance and streaming](chunk-invariance-and-streaming.md#why-memory-stays-bounded)).

**`ModelBank` by itself works back to 1.28.1, when `PySeries._export` was introduced.** Testing one wheel across 17 `py-polars` releases produced identical numerical outputs everywhere it ran. Releases 1.26.0 and 1.27.1 failed immediately with `AttributeError` before moving data, while 1.28.0 failed due to a bug in Polars itself.

**The `<3` upper bound is backed by empirical testing on Polars 2.x plus continuous CI coverage.** The ceiling moved from `<2` to `<3` in 0.5.1 after testing against `2.0.0rc1`: the entire suite passed with identical numbers to 1.44, all interfaces worked, and `LazyFrame.collect_batches` stayed compatible. One behavior even improved: failing downstream queries stopped draining the bank's IO source early, avoiding unwanted `save_state` writes on aborted long streams. Moving the ceiling up on a release candidate affected no normal installs because package resolvers skip pre-releases by default. Every release runs a blocking test leg on the newest Polars, reinforced by weekly newest-Polars CI runs.
