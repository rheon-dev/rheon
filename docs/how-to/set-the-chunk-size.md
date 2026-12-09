<!-- kind: how-to -->
# Set the chunk size

Tune `chunk_size` when running a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) over a query or frame to balance throughput against peak memory. Larger chunks amortize per-chunk overhead on wide inputs, while smaller chunks keep fewer rows in flight.

## Prerequisites

Prepare rheon and a query or frame to run through a bank:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The example reads `ticks.parquet` and `df` — the same 400 rows across four stocks in `stock_id`.
- A bank running over a Polars query or frame.

## Set how many rows the bank takes at a time

A model bank processes its stream one [chunk](../GLOSSARY.md#the-model-bank-and-what-it-reads) at a time, sized by `chunk_size` on the execution call.

**Changing `chunk_size` affects speed and memory only, never predictions.** It changes only which rows carry `coef`, `support_coef`, and the companion standard errors (`se_coef`, `se_coef_hc0`, `se_coef_hac`). By default, those fields appear on each group's last non-skipped row in each chunk ([Why the chunking cannot change the numbers](../explanation/chunk-invariance-and-streaming.md#why-the-chunking-cannot-change-the-numbers)).

1. **Pass `chunk_size=` to any streaming query call** to override the default of `100,000` rows. `lf.rheon.fit_predict`, `lf.rheon.predict`, `rp.fit_predict`, `rp.predict`, `ModelBank.fit_predict_batches`, `ModelBank.fit`, `rp.eval.grid_search`, `with_windows`, `refresh_time`, `rp.stream.merge`, and `rp.stream.bars` all accept `chunk_size` (reading 100,000 rows per chunk by default).
2. **Split an in-memory frame into chunks by passing `chunk_size=`** to `df.rheon.fit_predict`, `df.rheon.predict`, `rp.fit_predict`, `rp.predict`, `ModelBank.fit`, or `ModelBank.fit_predict_batches`. Without `chunk_size`, those calls process an in-memory frame whole, and `ModelBank.fit_predict` always treats its input frame as one chunk.
3. **Fix coefficient emission regardless of chunk size** by setting `coef_every` or `max_rows_between_coefs` on the spec ([OUTPUTS.md](../OUTPUTS.md#fields-most-models-write)).

## Key parameters

Balance per-chunk hand-off overhead, peak in-flight memory, and coefficient cadence with these core parameters:

| parameter | default | effect |
|---|---|---|
| `chunk_size` | `100,000` (lazy queries); whole frame (eager `DataFrame`) | Maximum rows processed per chunk on `fit_predict`, `predict`, `fit`, `fit_predict_batches`, `grid_search`, and `rp.stream.*` calls. |
| `coef_every` (on spec) | `None` | Clock cadence for `coef` and `support_coef` emission so emitted rows stay independent of `chunk_size`. |
| `max_rows_between_coefs` (on spec) | `None` | Row cadence for `coef` and `support_coef` emission; triggers alongside `coef_every` when both are set. |
| `max_total_bytes` (on `fit_predict` / `ModelBank`) | `None` | Caps bank state memory alongside smaller chunks when total RAM is constrained. |

## Check that the predictions did not move

**Run the same spec at two chunk sizes and compare predictions.** Here `ticks.parquet` runs in 10-row chunks, in one 100,000-row chunk, and as a single eager frame `df`. Across 40 ten-row chunks over four stocks, `coef` appears on `156` rows (`4 × 40` minus the first chunk's four groups, which have only two or three rows and are still warming up).

This example uses `ticks.parquet` and `df` from [Example data](../EXAMPLE-DATA.md):

```python
# Run the same spec in 10-row chunks, 100,000-row chunks, and as one eager frame.
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", gap_cap=300.0,
                       half_life=50.0, group="stock_id")
query = pl.scan_parquet("ticks.parquet")
small = query.rheon.fit_predict([spec], chunk_size=10).collect()       # 10 rows per chunk
large = query.rheon.fit_predict([spec], chunk_size=100_000).collect()  # whole file in one chunk
whole = rp.ModelBank([spec]).fit_predict(df)                            # eager frame is always one chunk

# Verify identical predictions while coefficient row counts follow the chunk boundaries.
def field(out, name):
    return out["ridge"].struct.field(name)

print("largest difference in pred_y:", (field(small, "pred_y") - field(large, "pred_y")).abs().max())
print("the same as the frame's:", field(large, "pred_y").equals(field(whole, "pred_y")))
print("rows carrying coef:", field(small, "coef").is_not_null().sum(), "at 10 rows a chunk,",
      field(large, "coef").is_not_null().sum(), "at 100,000")
```

```text
largest difference in pred_y: 0.0
the same as the frame's: True
rows carrying coef: 156 at 10 rows a chunk, 4 at 100,000
```

| what you see | what it means | what to do |
|---|---|---|
| count of non-null `coef` and `support_coef` rows changes across chunk sizes | unscheduled coefficients emit on each group's last non-skipped row per chunk | set `coef_every` or `max_rows_between_coefs` on the spec |
| low throughput on a wide frame with thousands of columns | fixed per-column hand-off overhead dominates small chunks | increase `chunk_size` (such as `20_000` or higher) |
| peak RAM climbs while streaming a Parquet file | several chunks stay in flight simultaneously alongside Parquet read-ahead | lower `chunk_size` and cap Polars read-ahead ([Bound a run's memory](bound-memory.md)) |
| eager `ModelBank.fit_predict(df)` runs as one chunk | `ModelBank.fit_predict` does not slice an in-memory frame | call `df.rheon.fit_predict(..., chunk_size=...)` or `bank.fit_predict_batches(df, chunk_size=...)` |

When peak memory comes from Parquet read-ahead or active group state rather than chunk height, cap every growth source in [Bound a run's memory](bound-memory.md). To scale throughput across groups or wide matrices instead of tuning chunk height alone, see [Use more cores](use-more-cores.md).

## Use larger chunks for a wide frame

**Increase `chunk_size` on wide frames so per-chunk hand-off overhead stays small.** Handing each chunk from Polars to the bank takes roughly `0.8 µs` per column. At `10,000` columns, that fixed `8 ms` hand-off adds `4 µs` per row at `2,000` rows per chunk versus `0.4 µs` per row at `20,000` (measured on 2026-09-08).

## Use smaller chunks for less memory

**Lower `chunk_size` when RAM is tight, because several chunks stay in flight simultaneously** — three on the command line and a few more in Python. See [Where the memory goes](../explanation/where-the-time-and-memory-go.md#where-the-memory-goes) for the full memory breakdown and [Bound a run's memory](bound-memory.md) to cap each component.

## Next steps

Extend this workflow with related guides and references:

- [Bound a run's memory](bound-memory.md) — cap Parquet read-ahead, group state, held rows, and snapshot rings.
- [Use more cores](use-more-cores.md) — parallelize across groups and wide Gram blocks with `threads` and `gram_threads`.
- [Read the coefficients](read-the-coefficients.md) — schedule chunk-invariant `coef` emission with `coef_every`.
- [Chunk invariance and streaming](../explanation/chunk-invariance-and-streaming.md) — why predictions never depend on chunk boundaries.
