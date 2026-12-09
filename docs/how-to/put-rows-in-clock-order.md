<!-- kind: how-to -->
# Put rows in clock order

Feed each group's rows to a model bank in clock order, resolve `OrderNotGuaranteedWarning` on Polars queries, and recover when the bank refuses an out-of-order chunk.

## Prerequisites

Make sure you have the library and a clocked stream ready:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The recipes read `df` (400 rows on numeric clock `t`) and `lf` (a lazy query over the same rows in `ticks.parquet`).
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) with a [clock](../GLOSSARY.md#time): a `clock=` column and the required `gap_cap=`. Float clock values must be finite and at most `1e100` in magnitude ([the range of numbers](../DATA-QUALITY.md#the-range-of-numbers)).

## Sort the rows before the bank

A [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) fits one model per [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) and [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) strictly in arrival order. Changing row order changes predictions and, for any decaying or sequential model, changes the fit itself.

The bank guards row order in two ways. First, before running a [query](../GLOSSARY.md#the-model-bank-and-what-it-reads), it warns about Polars steps that do not promise row order: a `join` or `group_by` without `maintain_order`, a `unique`, or a multi-key sort without `maintain_order=True`. Second, during execution, it refuses any [chunk](../GLOSSARY.md#the-model-bank-and-what-it-reads) where a group's [clock](../GLOSSARY.md#time) [steps back](../GLOSSARY.md#time) within a [session](../GLOSSARY.md#time), unless `restart_after_step_back` triggers a [reset](../GLOSSARY.md#time) or `on_step_back="skip"` drops the late row. See [Why you set the row order](../explanation/chunk-invariance-and-streaming.md#why-you-set-the-row-order) for the full design rationale.

Put the rows in clock order before feeding the bank so every chunk arrives sorted:

1. **Sort by the clock before the bank with `maintain_order=True`.** Sorting holds all rows in memory while reordering, so datasets larger than RAM must be written to disk in clock order ahead of time and checked with [Check the result](#check-the-result). Because the bank tracks each group's clock independently, groups may interleave row by row, and one sort by the clock orders every group. Two rows sharing a clock value are zero units apart (not a step back). The second row is predicted after learning the preceding row, so `maintain_order=True` preserves tie order. This recipe uses `lf` from [Example data](../EXAMPLE-DATA.md):

   ```python
   ordered = lf.sort("t", maintain_order=True)              # lazy query: nothing runs yet
   ```

   For an in-memory frame, call `df.sort("t", maintain_order=True)`. For command-line runs, pre-sort the file with `pl.scan_parquet("in.parquet").sort("t", maintain_order=True).sink_parquet("sorted.parquet")`. When feeding chunks from a Python loop, sort the entire stream before splitting it into chunks—sorting inside each chunk misses rows that arrive late across chunk boundaries.

2. **Preserve row order across Polars query steps that can shuffle rows.** Because Polars processes queries in parallel blocks, an unconstrained `join`, `group_by`, or `unique` can return rows in an arbitrary order that varies across runs. Sorting by the clock afterward restores cross-timestamp order, while tied timestamps keep whatever order that step produced. Add the matching option on each step:

   | Polars step that can reorder rows | order guarantee |
   |---|---|
   | `join` | `maintain_order="left"` |
   | `group_by` | `maintain_order=True` |
   | `unique` | sort afterward by the clock and a tie-breaking column, with `maintain_order=True` |
   | `sort` | `maintain_order=True` |
   | any other reordering step | sort by the clock and a tie-breaking column, with `maintain_order=True`, before the bank |

3. **Run the query and check for `OrderNotGuaranteedWarning`.** Before reading rows, the bank inspects the query and warns about each unordered step with its fix. This recipe joins `lf` (from [Example data](../EXAMPLE-DATA.md)) to a venue-fee table, first without `maintain_order` and then with `maintain_order="left"`:

   ```python
   import textwrap
   import warnings

   # Build a per-venue fee table and a ridge spec reading it.
   pl.DataFrame({"venue": ["X", "Y"], "fee": [0.1, 0.2]}).write_parquet("fees.parquet")
   priced = rp.spec.ewridge("priced", targets=["y"], features=["x0", "fee"], half_life=100.0)
   # Run the join without and with maintain_order="left", capturing any order warning.
   for order in [None, "left"]:
       joined = lf.join(pl.scan_parquet("fees.parquet"), on="venue", **({"maintain_order": order} if order else {}))
       with warnings.catch_warnings(record=True) as caught:
           warnings.simplefilter("always")
           joined.rheon.fit_predict([priced]).collect()
       said = [str(w.message) for w in caught if issubclass(w.category, rp.OrderNotGuaranteedWarning)]
       print(f"maintain_order={order!r}:", textwrap.fill(said[0], 100) if said else "no warning")
   ```

   ```text
   maintain_order=None: lf.rheon.fit_predict: the query's row order is not guaranteed, and an online model learns in row
   order. Its steps that leave the order open (a join without maintain_order) let Polars give the rows
   in another order when it runs the query, so the output can change from run to run. Fix the order
   with maintain_order="left" on a join, maintain_order=True on a group_by, or a sort after a unique()
   or before the bank, or, where the order is fixed by other means, silence this warning with
   `warnings.simplefilter("ignore", rheon.polars.OrderNotGuaranteedWarning)`.
   maintain_order='left': no warning
   ```

   The warning never aborts a run, and it can miss steps that Polars cannot serialize for inspection. When you have already guaranteed the order outside Polars, suppress it with `warnings.simplefilter("ignore", rp.OrderNotGuaranteedWarning)`.

## Key parameters

Control clock validation, order-preserving Polars operators, session resets, and step-back handling with these six parameters:

| parameter | default | effect |
|---|---|---|
| `clock`, `gap_cap` (spec) | `None` | Clock column and required maximum decay step across gaps; enforces non-decreasing order per group and session. |
| `maintain_order` (Polars) | `False` / `None` | Pass `maintain_order=True` on `sort`/`group_by` and `maintain_order="left"` on `join` to keep deterministic order and silence `OrderNotGuaranteedWarning`. |
| `session`, `session_gap` (spec) | `None` | Session column and boundary step (or `"reset"`), allowing clocks to reset cleanly between trading days or sessions. |
| `on_step_back` (spec) | `"error"` | Step-back policy: `"error"` refuses the whole chunk with bank state untouched, while `"skip"` drops late rows with null outputs. |
| `restart_after_step_back` (spec) | `None` | Threshold above which a backward clock jump resets the model for stream replays while smaller steps back obey `on_step_back`. |
| `bank.skip_learned(frame)` | `clock_runs_on=False` | Drops rows already learned by a loaded state file before resuming on overlapping input. |

## Check the result

Confirm that your query runs with zero `OrderNotGuaranteedWarning` warnings and zero step-back errors. To verify an input stream directly before feeding a bank, count negative clock differences within each `group=` and `session=` combination using Polars' `diff`. This check inspects `ordered` from step 1 over `stock_id` and `session`:

```python
# Count backward clock steps within every (stock_id, session) group.
steps_back = ordered.select((pl.col("t").diff().over("stock_id", "session") < 0).sum()).collect().item()
print(f"steps back: {steps_back}")
```

```text
steps back: 0
```

| what you see | what it means | what to do |
|---|---|---|
| `OrderNotGuaranteedWarning` when building a lazy query | a Polars `join`, `group_by`, `unique`, or multi-key `sort` may shuffle rows across runs | add `maintain_order="left"` on `join`, `maintain_order=True` on `group_by`/`sort`, or sort by clock and tie-breaker before the bank |
| `ValueError` naming a spec, clock column, and 0-based row index | a group's clock stepped back within a session | sort input before the bank, call `bank.skip_learned`, set `session` / `session_gap`, or configure `restart_after_step_back` / `on_step_back="skip"` |
| `steps_back > 0` in the pre-bank check | rows are out of order inside at least one `(group, session)` pair | sort by clock, or write pre-sorted Parquet files for streams larger than RAM |
| tied timestamps yield different predictions across runs | `sort("t")` without `maintain_order=True` reordered rows sharing one clock value | pass `maintain_order=True` or include a deterministic tie-breaking column |

To combine multiple pre-sorted streams lazily without an in-memory sort, use `rp.stream.merge` ([Merge streams by the clock](merge-streams-by-the-clock.md)); to tune session boundaries, clock caps, and replay policies in full, see [Handle sessions, gaps and steps back](handle-sessions-gaps-and-steps-back.md).

## Fix a chunk the bank refused

**By default, any backward clock step within a group and session refuses the entire chunk before learning a single row.** The bank validates every group's clock across every spec up front, leaving its state unchanged on refusal. Only `restart_after_step_back` (which resets the model on larger jumps) or `on_step_back="skip"` (which drops late rows) overrides that refusal. Because `predict` never learns, it never refuses a row for its clock.

**The refusal error names the spec, clock column, step-back size, and 0-based row index.** On a temporal clock, the step size prints as a duration such as `1d`. The row index counts from 0 within the frame passed to `ModelBank.fit_predict`, or from 0 across the full stream under `fit_predict_batches`, `fit`, a lazy query, or the command line.

**Re-feed the corrected stream according to how you ran it.** In a manual `ModelBank.fit_predict` loop, fix the refused chunk and pass it again to the same bank. Under `fit_predict_batches`, `fit`, a query, or the command line, the bank has already learned the preceding chunks, so fix the input and rerun from the start. If you resumed from a [saved state](../GLOSSARY.md#saving-and-serving), reload it via `rp.ModelBank.load` and filter the fixed input with `bank.skip_learned` (passing `load_state=` to a query, or `--load-state` and `--skip-learned` on the command line). Otherwise, start from a bank with nothing learned.

Choose the remedy that matches the root cause:

| cause of the step back | remedy |
|---|---|
| unsorted rows | sort by the clock before the bank ([step 1](#sort-the-rows-before-the-bank)) |
| input overlapping a saved state (such as rerunning a day) | drop already-processed rows with `bank.skip_learned(frame)` or `--skip-learned` ([Resume on input that overlaps the state](resume-from-a-saved-state.md#resume-on-input-that-overlaps-the-state)) |
| a new session (such as the next trading day) | set `session=` to the session column and `session_gap=` to the step to apply (or `"reset"`), allowing clock resets at session boundaries ([Handle sessions, gaps and steps back](handle-sessions-gaps-and-steps-back.md)) |
| a stream replay or feed reset | set `restart_after_step_back` below the replay jump so larger steps back reset the model while smaller ones remain guarded |
| occasional late rows from a live feed that may be dropped | set `on_step_back="skip"` on the spec: each late row receives null outputs, leaves its group's state and clock untouched, does not affect other groups, increments `clock_backwards` in `bank.summary()`, and emits one `ReadinessWarning` per chunk ([Skip late rows or reset on replays](handle-sessions-gaps-and-steps-back.md#skip-late-rows-or-reset-on-replays)). Skipped rows are never reordered, so their targets are lost; sort the input whenever every row must count |

This recipe uses `df` from [Example data](../EXAMPLE-DATA.md) to demonstrate all three cases: refusing a late row at `t = 6`, learning the sorted rows, and resetting on a replayed prefix under `restart_after_step_back=1.0`:

```python
import textwrap

late = df.head(10)[[0, 1, 2, 3, 4, 5, 7, 8, 6, 9]]           # t runs 0..5, 7, 8, 6, 9
strict = rp.spec.ewridge("strict", targets=["y"], features=["x0"], clock="t", half_life=100.0, gap_cap=300.0)
# Unsorted input: the bank refuses the chunk and names row 8.
try:
    rp.ModelBank([strict]).fit_predict(late)
except ValueError as err:
    print(textwrap.fill(str(err), 100, break_long_words=False, break_on_hyphens=False))   # keep the docs URL intact

# Sorted input: all 10 rows are learned.
bank = rp.ModelBank([strict])
bank.fit_predict(late.sort("t"))
print(f"sorted: {bank.summary()['rows_learned'][0]} rows learned")

# Replayed prefix: restart_after_step_back=1.0 resets the model when t jumps back from 5 to 0.
replayed = pl.concat([df.head(6), df.head(4)])               # t runs 0..5, then 0..3 again
lenient = rp.spec.ewridge("lenient", targets=["y"], features=["x0"], clock="t", half_life=100.0, gap_cap=300.0,
                          restart_after_step_back=1.0)       # steps back > 1.0 reset the model
bank = rp.ModelBank([lenient])
bank.fit_predict(replayed)
counts = bank.summary().row(0, named=True)
print(f"replayed: clock_backwards {counts['clock_backwards']}, resets {counts['resets']}")
```

```text
spec "strict": clock column "t" steps back by 2 at row 8 (counting from 0), and
restart_after_step_back is not set, so the bank refused the chunk and learned none of it. Sort the
rows by the clock, skip the rows a saved state has learned with ModelBank.skip_learned (or
--skip-learned), or set restart_after_step_back below 2 to reset the model at such a step back (0
resets it at every one). See
https://github.com/rheon-dev/rheon/blob/main/docs/how-to/put-rows-in-clock-order.md#fix-a-chunk-the-bank-refused
for which to choose.
sorted: 10 rows learned
replayed: clock_backwards 1, resets 1
```

## Next steps

Extend this workflow with related guides and references:

- [Handle sessions, gaps and steps back](handle-sessions-gaps-and-steps-back.md) — configure `gap_cap`, `session_gap`, `on_step_back`, and `restart_after_step_back`.
- [Merge streams by the clock](merge-streams-by-the-clock.md) — combine multiple pre-sorted streams lazily without buffering them in memory.
- [Resume from a saved state](resume-from-a-saved-state.md#resume-on-input-that-overlaps-the-state) — skip already-learned rows safely with `bank.skip_learned` or `--skip-learned`.
- [Why you set the row order](../explanation/chunk-invariance-and-streaming.md#why-you-set-the-row-order) — how arrival order governs streaming predictions and chunk invariance.
