<!-- kind: explanation -->
# Chunk invariance and streaming

When running a model bank over streams larger than memory, it helps to know exactly which results stay invariant and which depend on input ordering. This guide explains why chunk boundaries and thread counts never alter numerical outputs, what keeps memory bounded, which Polars operators break streaming, and how the bank verifies row order.

**A model bank processes rows strictly in arrival order and retains only compact model state.** A [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) maintains an independent model for every [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) and [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) (rows sharing one value of `group=`). It consumes the [stream](../GLOSSARY.md#the-model-bank-and-what-it-reads) in [chunks](../GLOSSARY.md#the-model-bank-and-what-it-reads) and carries each model's [state](../GLOSSARY.md#saving-and-serving) seamlessly across chunk boundaries:

```text
  chunk 1 (rows 0..N-1)  ──►  bank updates state  ──►  chunk 2 (rows N..2N-1)  ──►  ...
         │                                                      │
         └────────── bit-for-bit identical whether N = 1 or N = 100,000 ───────────┘
```

Three guarantees follow directly from this architecture:

| guarantee | why it holds |
|---|---|
| any chunking yields bit-for-bit identical numbers | rows are learned sequentially, and chunk boundaries trigger no model event |
| memory stays independent of stream length | models keep [running sums](../GLOSSARY.md#fitting-a-model) or bounded parameters instead of raw rows; delays such as [`embargo`](../GLOSSARY.md#time) buffer only unreleased rows |
| every prediction is out-of-sample | each row is predicted before it is learned ([Why every prediction is out-of-sample](out-of-sample.md)) |

All three hold for whatever order the stream arrives in. Because row order determines the numbers, the bank validates ordering without ever reordering rows itself.

## Why the chunking cannot change the numbers

**Chunk boundaries are invisible to every model.** Each row of a group updates the exact state left by the previous row of that group, whether both arrived in the same chunk or across separate chunks. Every scheduled action is driven by the [clock](../GLOSSARY.md#time), accumulated weight, or row count — never by chunk boundaries. That covers [decay](../GLOSSARY.md#time), [solves](../GLOSSARY.md#fitting-a-model), [hard window](../GLOSSARY.md#fitting-a-model) snapshots, [`embargo`](../GLOSSARY.md#time) releases, and [formula target](../GLOSSARY.md#fitting-a-model) lookahead windows. Processing 1 chunk or 1,000 produces identical 64-bit floats. Saving and resuming between chunks matches an uninterrupted pass too, because a saved state captures everything carried across a chunk boundary ([A bank's state and resuming it](state-and-resuming.md)).

**Only periodic coefficient emission depends on chunk boundaries, and only under the default schedule.** By default, a model emits `coef` (along with `support_coef`, `se_coef`, `se_coef_hc0`, and `se_coef_hac`) on each group's final non-[skipped](../GLOSSARY.md#the-model-bank-and-what-it-reads) row per chunk. Smaller chunks therefore populate coefficients on more rows, each reflecting the fit right after that row. Setting `coef_every` or `max_rows_between_coefs` pins coefficient output to clock intervals or row counts so even those positions stay chunk-invariant ([Read the coefficients](../how-to/read-the-coefficients.md#choose-which-rows-carry-coef)).

The example below fits `df` (from [Example data](../EXAMPLE-DATA.md)) as a single 400-row chunk and again as 400 single-row chunks via `fit_predict_batches`. Notice that rows 0 and 1 emit no `coef` in either run because solving three coefficients requires at least three rows:

```python
spec = rp.spec.ewridge("m", targets=["y"], features=["x0", "x1"], clock="t", half_life=100.0, gap_cap=300.0)
one_chunk = rp.ModelBank([spec]).fit_predict(df)["m"]                                       # process all 400 rows in one chunk
by_row = pl.concat(rp.ModelBank([spec]).fit_predict_batches(df, chunk_size=1))["m"]       # process 400 single-row chunks
print(f"largest difference in pred_y: {(one_chunk.struct.field('pred_y') - by_row.struct.field('pred_y')).abs().max()}")
print(f"rows with coef: {one_chunk.struct.field('coef').is_not_null().sum()} as one chunk, "
      f"{by_row.struct.field('coef').is_not_null().sum()} as 400")
```

```text
largest difference in pred_y: 0.0
rows with coef: 1 as one chunk, 398 as 400
```

## Why the thread count cannot change the numbers

**Models never share mutable state across specs or groups, so threading affects speed only.** The bank distributes `(spec, group)` work items across its worker pool (configured via `threads=`), while every group's rows still advance strictly in order through its own model. Wide models can also parallelize a single group's update across threads via `gram_threads` (`ewridge`, `ew_cov`) or `shards` (`marginal`) using deterministic reductions. Any thread count therefore produces bit-for-bit identical outputs ([Use more cores](../how-to/use-more-cores.md)).

## Why memory stays bounded

**Memory scales with model state and active buffers, never with total rows processed.** A model built on running sums uses the same bytes after a million rows as after ten thousand. Because every execution mode streams chunk by chunk, input rows live in RAM only while their chunk is active or while waiting on a delay. Peak memory splits into four buckets:

| bucket | scales with | bound |
|---|---|---|
| model state | specs, settings, and active groups | independent of stream length; hard-window snapshot rings and `marginal` bins cap at 256 MiB each by default, and `max_total_bytes` caps total bank memory (1 GiB by default) |
| active chunks | `chunk_size` | a small fixed number of chunks in flight |
| buffered rows for `embargo`, `label_clock`, or formula targets | delay duration or lookahead window times arrival rate | independent of stream length; bounded by `max_total_bytes` and `max_held_rows` (with `held_overflow`) |
| Polars read-ahead | Polars' thread count | controlled via Polars settings ([Bound a run's memory](../how-to/bound-memory.md#cut-what-polars-reads-ahead)) |

See [Peak memory of each way of running a bank](../PERFORMANCE.md#peak-memory-of-each-way-of-running-a-bank) for full-run measurements and [Where the memory goes](where-the-time-and-memory-go.md#where-the-memory-goes) for state sizes from 10,000 to 1,000,000 rows.

**Place `filter` steps after the bank rather than before it.** Filtering before the bank causes Polars to decode several Parquet row groups ahead per thread. Over 12M rows, peak process memory reached 2.53 GB with a pre-bank filter versus 0.78 GB with the same filter placed after the bank (measured 2026-09-02; [how it was measured](../PERFORMANCE.md#how-the-numbers-are-made)). Note that pre- and post-bank filters also differ semantically: filtering after the bank only drops output rows, while filtering before it removes rows from learning. To exclude rows from learning without triggering pre-bank read-ahead, assign them weight `0` instead ([Hold a row back](../how-to/hold-a-row-back.md#keep-a-model-from-learning-rows-in-a-query)). Zero-weight rows still receive predictions, leave model state unchanged, and do not advance the clock, so the next learned row decays as if they were absent.

**Computing columns inside the [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) right before a slower bank also triggers Polars read-ahead.** Polars buffers up to roughly ten blocks per thread between a Parquet scan and multi-threaded operators like `with_columns`. On 4M rows, adding `with_columns` before the bank pushed peak memory to 848 MB. Scanning directly and computing that column per chunk from `collect_batches()` before calling `bank.fit_predict` kept peak memory at 279 MB. Add non-input columns after the bank, or compute input columns per chunk via `lf.collect_batches()` when minimizing RAM.

## What streams, and what does not

**A pipeline streams end to end only when every operator processes one chunk at a time.** Three execution modes keep memory bounded from input to output:

| execution mode | input | output |
|---|---|---|
| lazy Polars query (`LazyFrame`) | `pl.scan_parquet` | `sink_parquet` (writes to disk without materializing results) |
| Python chunk loop | `lf.collect_batches()` passed chunk by chunk to `bank.fit_predict` | handled per chunk by your loop |
| `rheon` command line | input file | output file |

**Blocking operators materialize the entire stream wherever they appear.** Placing `sort` before the bank buffers all input rows in RAM; calling `collect()` buffers the entire output frame. Similarly, Polars' grouped `rolling` (`.over("group")` or `group_by=`) holds every input row in memory: on 12M rows, peak memory reached 6.5 GB with `.over("group")` and 1.7 GB with `group_by=`, versus 0.25–0.28 GB ungrouped. Use a spec's `group=` parameter instead so rheon tracks one compact set of running sums per group.

## Why you set the row order

**Prepare clock order before the bank, because rheon never reorders rows.** Ingestion, joins, and sorting belong to Polars or an upstream stream processor (see [What this is not](../../README.md#what-this-is-not)). The bank buffers rows only until delayed targets resolve under `embargo`, `label_clock`, or a formula target's lookahead window. Even then, rows are learned in arrival order — except under `label_clock`, which learns each row at its individual target arrival time ([Learn targets known late](../how-to/learn-targets-known-late.md#give-each-row-its-own-target-time)).

**Row order governs predictions and, for most models, the fitted state.** Because every row is predicted from prior rows and most models decay or step row by row, permuting rows changes outputs. Streaming execution can also alter Polars' ordering compared with eager execution: `join` and `group_by` preserve order only when requested, and streaming `unique` never preserves order without a trailing `sort`. See [Put rows in clock order](../how-to/put-rows-in-clock-order.md) for the exact ordering flags, `OrderNotGuaranteedWarning`, and step-back errors.

**The bank enforces ordering in three places without reordering data.** It warns on unordered queries and rejects invalid chunks before mutating model state:

| check | scope | action on disorder |
|---|---|---|
| query plan check | `join`, `group_by`, or `unique` without a trailing `sort`, or multi-key `sort` without `maintain_order=True` | emits `OrderNotGuaranteedWarning` naming the step and fix; execution continues |
| clock check | each group's clock within each [session](../GLOSSARY.md#time), row by row, for every spec with `clock` | raises an error refusing the chunk on a [step back](../GLOSSARY.md#time), unless `restart_after_step_back` triggers a [reset](../GLOSSARY.md#time) or `on_step_back="skip"` drops the late row |
| group-key check | key ordering under `group_close="monotone"` (numeric order for integers, lexicographic order for String/Categorical) | raises an error refusing the chunk on a decreasing key because a [closed group](../GLOSSARY.md#saving-and-serving) cannot reopen |

**Clock order is checked independently per group within each session.** Interleaved groups can arrive in any cross-group rhythm as long as each group's own timestamps stay non-decreasing within a session. Equal timestamps have a zero step and never trigger a step-back error. Rows with null or out-of-range features or weights (nonzero weights outside `1e-100` to `1e100`) are skipped, yet their clocks are still validated. Float clock values past `1e100` in magnitude are refused by row. Serving via `predict` never rejects clock steps because it never mutates state.

**The query check is best-effort and never aborts a run.** It inspects Polars' query explanation (`explain()`) and walks the plan only when it sees a join, aggregation, `unique`, or `sort`. Any step followed by a `sort` passes unless that sort uses multiple keys without `maintain_order=True`, which leaves tied keys in arbitrary order. In tests on both Polars 1.44.2 and 2.0.0, sorting 10,000 rows by two keys without `maintain_order=True` reordered 2,109 rows relative to a stable sort, whereas a single-key sort reordered zero. For a `join` with `maintain_order="left"`, the check inspects only the left branch, and plans Polars cannot serialize pass silently. The check runs on queries passed to `fit`, `fit_predict_batches`, and `.rheon` lazy methods, not on eager frames fed manually in a Python loop. If you already know a query preserves order, silence the warning with `warnings.simplefilter("ignore", rp.OrderNotGuaranteedWarning)`.

**`ModelBank.fit` skips the warning whenever the final state is order-invariant.** That applies when every spec is `ewridge` or `rls` with decay disabled and no order-sensitive settings are enabled. Order-sensitive settings include hard windows, sessions, weights, embargoes, `label_clock`, drift resets, `coef` cadences, formula targets, and diagnostics other than `emit_drift`, `emit_clocks`, and `emit_error_inflation` (see `fit`'s docstring for the full list). Because those models' running sums are order-invariant up to floating-point rounding ([Time and decay](time-and-decay.md#without-a-decay)) and `fit` discards per-row predictions, input order cannot alter the saved state.
