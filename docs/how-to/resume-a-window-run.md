<!-- kind: how-to -->
# Resume a window run

Save and reload `rp.stream.with_windows` state across file boundaries or sliced reads (`head(n)`) so multi-part window computations match one uninterrupted pass bit for bit.

## Prerequisites

Prepare rheon, a clock-ordered stream split cleanly between timestamps, and matching `with_windows` arguments:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. These examples read `trades` (quotes interleaved with trades, saved as `trades.parquet`, where `mid` is always populated and `side`, `quantity`, and `price` are null on quotes).
- Identical `with_windows` formulas (including `ties="instant"` or `"prefix"`), clock keywords, and [clock](../GLOSSARY.md#time) kind across saving and resuming calls — any mismatch raises `ValueError` on `load_state=`. See [Make features that look back over the stream](make-window-features.md).
- Input parts cut cleanly between timestamps: resuming on a file that starts at the exact last timestamp already read is refused (see [Check the result](#check-the-result)). For streams restricted to fixed daily trading hours, `rp.ops.active_time` breaks overnight timestamp ties so daily cuts resume cleanly ([Learn only during fixed hours](learn-only-during-fixed-hours.md)).
- A rheon build at least as new as the one that saved the state. Window states load in every later release; older builds refuse newer state versions by number, and a state a development build wrote between two releases, at a version no release wrote, is refused by its number too.

A [formula target](../GLOSSARY.md#fitting-a-model) inside a spec's `targets` saves automatically inside its model bank's state rather than separately ([A bank's state and resuming it](../explanation/state-and-resuming.md)). For internal state layout details, see [Saving and resuming a window run](../WINDOWS.md#saving-and-resuming-a-window-run).

## Resume on the next file

Use this workflow when your stream arrives as sequential files such as one Parquet file per day.

1. **Pass `save_state=` on the first file's `.rheon.with_windows` call.** Every row whose windows have closed is emitted immediately, while rows with open forward windows are buffered inside the saved state alongside running window sums. Backward windows finish on the last timestamp of the file so those rows emit now (and the next file must start strictly after that timestamp).
2. **Pass `load_state=` with the same path on the next file.** Pending buffered rows from the previous file emit first as soon as their forward windows close, followed by the new file's rows.
3. **Pass `save_state=` on the second file as well** whenever a third file will follow.

This example splits `trades` at row 2,000 into two Parquet files and verifies that resuming reproduces one uninterrupted pass (using `trades` from [Example data](../EXAMPLE-DATA.md)):

```python
# Compute a forward 1-minute VWAP in one uninterrupted pass as the reference.
next_minute = dict(half_life="10s", window_size="1m", reverse=True)
vwap = dict(fwd_vwap=rp.ops.ewm_sum(pl.col("price") * pl.col("quantity"), **next_minute) / rp.ops.ewm_sum("quantity", **next_minute))
clock = dict(clock="ts", gap_cap="5m", group="symbol")
one_run = rp.stream.with_windows(trades, **vwap, **clock)

# Split trades into two files, saving state after file 1 and resuming on file 2.
trades.head(2000).write_parquet("day1.parquet")
trades.slice(2000).write_parquet("day2.parquet")
first = pl.scan_parquet("day1.parquet").rheon.with_windows(**vwap, **clock, save_state="w.state").collect()   # trailing open rows wait in state
second = pl.scan_parquet("day2.parquet").rheon.with_windows(**vwap, **clock, load_state="w.state").collect()  # buffered rows emit first
print(f"two files: {first.height} rows, then {second.height}; one run's output: {pl.concat([first, second]).equals(one_run)}")
```

```text
two files: 1884 rows, then 1116; one run's output: True
```

The first file emits `1,884` rows and saves the remaining `116` rows whose 1-minute forward windows have not closed yet; the second run closes and emits those `116` rows before its own `1,000` rows.

## Resume a run stopped by a slice

Use this workflow when a query stops early via `head(n)` and a later pass continues through the same unsliced file.

1. **Run the sliced query with `save_state=`.** It pulls only enough input rows to close the windows of the `n` requested rows, recording the consumed row count, the first row's clock/session, and the boundary rows read.
2. **Re-run the full unsliced input with `load_state=`.** The operator detects the same input, skips all consumed input rows, and emits the rest.

This example stops after `head(500)` on `trades.parquet`, then resumes on the full file (reusing `vwap`, `clock`, and `one_run` from [Resume on the next file](#resume-on-the-next-file) and `trades.parquet` from [Example data](../EXAMPLE-DATA.md)):

```python
head = pl.scan_parquet("trades.parquet").rheon.with_windows(**vwap, **clock, save_state="h.state").head(500).collect()  # stop after 500 emitted rows
rest = pl.scan_parquet("trades.parquet").rheon.with_windows(**vwap, **clock, load_state="h.state").collect()            # skip consumed prefix and finish
print(f"head(500), then the rest: {head.height} rows, then {rest.height}; one run's output: {pl.concat([head, rest]).equals(one_run)}")
```

```text
head(500), then the rest: 500 rows, then 2500; one run's output: True
```

**Always pass `session=` (such as the trading date) when your clock starts over at the same timestamp each day.** Otherwise the next day's file opens with the exact same timestamp as the saved file and looks like the same input. **Similarly, if distinct inputs can share identical values at the cut boundary (such as a fixed daily grid), resume only on the original input** so another file is not mistaken for it.

## Key parameters

Control state persistence, clock boundaries, and open-group memory on `rp.stream.with_windows` and `.rheon.with_windows` with these main parameters:

| parameter | default | effect |
|---|---|---|
| `save_state` | `None` | Writes running sums and buffered open forward-window rows to disk when the query or slice ends. |
| `load_state` | `None` | Reloads a saved state path or bytes when the query is built; formulas, `ties`, and clock settings must match. |
| `clock` / `gap_cap` | `None` | Clock column and maximum step before a clock break closes open windows (`gap_cap` is required with `clock`). |
| `session` | `None` | Resets windows at session boundaries and prevents a new day's opening timestamp from colliding with a sliced save. |
| `group` | `None` | Tracks independent window and resume state per group key. |
| `max_total_bytes` | `None` | Caps total open-group state bytes across all window operators (`float("inf")` disables the cap). |

## Check the result

**Concatenate the multi-part outputs with `pl.concat` and verify exact equality against one uninterrupted pass**, as shown in both recipes above.

**Every resumed run refuses an input starting at the last timestamp read unless it begins a new session** — under both `ties="instant"` and `ties="prefix"`. Cutting a file mid-timestamp is indistinguishable from repeating rows already processed, which would duplicate output rows. Without a `clock` column there is no timestamp to check, so repeated rows are not detected automatically.

**A state saved under a slice inspects the resumed input's opening rows to decide whether to skip, continue, or refuse** (raising `polars.exceptions.ComputeError` under py-polars 1.x or `ValueError` under 2.0, naming `another input`):

| resumed input after a sliced save | operator behavior | action if refused |
|---|---|---|
| same input, unsliced | skips consumed rows and emits the remainder | |
| next sequential file (first row steps forward, begins a new session, or triggers `restart_after_step_back`) | skips nothing and emits buffered rows before the new file | |
| overlapping file or hand-sliced input starting at or before the last row read | refused | start the file strictly after the last timestamp read |
| row-count run (no `clock` column) without a new session at row 0 | refused (row-count clocks advance on every row) | add a `clock` column or begin each file with a new `session` |
| different input matching row 0 but diverging at the cut point or ending early | refused | resume on the original input file |

This check feeds an overlapping slice into `h.state` and prints the refusal message (using `trades` from [Example data](../EXAMPLE-DATA.md), plus `vwap` and `clock`):

```python
trades.slice(300).write_parquet("overlap.parquet")                   # starts before the last row consumed by h.state
try:
    pl.scan_parquet("overlap.parquet").rheon.with_windows(**vwap, **clock, load_state="h.state").collect()
except (ValueError, pl.exceptions.ComputeError) as e:                # wrapped in ComputeError on py-polars 1.x
    message = str(e)[str(e).index("with_windows"):]
    print(message.split(". ")[0])
```

```text
with_windows: the state was saved from a slice of its input, and this is another input: it starts before the last row the state read
```

Common resume errors follow directly from formula or boundary mismatches:

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` on `load_state=` naming formulas, `ties`, or clock settings | the resumed query differs from the query that saved the state | pass identical window formulas, `ties`, and clock keywords on save and load |
| error naming `another input` or an overlapping timestamp | the next file starts at or before the last processed timestamp without starting a new session | cut files strictly between timestamps, pass `session=`, or use `rp.ops.active_time` |
| next day's file mistaken for the previous sliced file | the clock starts at the same wall time each day with no `session=` column | pass `session=` (such as trading date) on both save and resume |
| `ValueError` naming a newer state version | the state was written by a newer rheon release than the current build | upgrade rheon to at least the release that saved the state |

When you need to save and resume a window operator together with a downstream model bank as one atomic unit, use [Checkpoint a pipeline of stages](checkpoint-a-pipeline-of-stages.md); to resume a model bank alone, see [Resume from a saved state](resume-from-a-saved-state.md).

## Next steps

Extend this workflow with related guides and references:

- [Checkpoint a pipeline of stages](checkpoint-a-pipeline-of-stages.md) — persist window stages and model banks atomically with `rp.stream.save_checkpoint`.
- [Resume from a saved state](resume-from-a-saved-state.md) — continue model bank learning across file cuts and overlapping inputs.
- [Make features that look back over the stream](make-window-features.md) — build causal backward and forward window features before a bank.
- [A window run's state](../STATE-WORKFLOW.md#a-window-runs-state) — full contract matrix and verification rules for saved window states.
