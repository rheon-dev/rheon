<!-- kind: how-to -->
# Save a state

Persist a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads)'s learned [state](../GLOSSARY.md#saving-and-serving) to a file or byte buffer so you can inspect it, serve predictions, or continue learning later. The same format works whether you run the bank in a Python loop, a lazy Polars query, or from the command line.

## Prerequisites

Prepare rheon, an input stream, and (for command-line runs) the `rheon` binary:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The examples use `lf` and `later`, lazy [queries](../GLOSSARY.md#the-model-bank-and-what-it-reads) over `ticks.parquet` and `today.parquet` ordered by clock `t`.
- For command-line saving: the `rheon` binary, [built from the source](../RUNNER.md#building-it-from-source), and a TOML config ([Run a bank from the command line](run-a-bank-from-the-command-line.md)).

## Pick the calls for the way the bank runs

Every execution mode writes the exact same binary state file — atomically (whole or not at all), wrapped in a checksummed envelope, and byte-for-byte identical across Python, queries, Rust, and the command line:

| execution mode | save with | load with |
|---|---|---|
| `ModelBank` object | `bank.save(path)`, or `bank.save_bytes()` for non-file storage | `rp.ModelBank.load(path)`, or `rp.ModelBank.load_bytes(blob)` |
| lazy Polars [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) (`LazyFrame`) | `save_state=` on `.rheon.fit_predict` | `load_state=` on `.rheon.fit_predict`, or path passed to `.rheon.predict` |
| command line (`rheon`) | `--save-state` (or `save_state` in TOML) | `--load-state` (or `load_state` in TOML) |

See [One state file, however the bank is run](../explanation/state-and-resuming.md#one-state-file-however-the-bank-is-run) for timing details and parity guarantees.

## Save from a query, and load the file back

In a query, `load_state=` and `save_state=` may point to the same path because `load_state` is read when constructing the query and `save_state` writes atomically after the last row finishes.

1. **Pass `save_state=` to `.rheon.fit_predict`.** The file is written once the bank finishes its final row.
2. **Execute the query** (for example with `sink_parquet` to stream output to disk without holding it in memory).
3. **Serve predictions from the saved file** using `rheon.predict(path)`.
4. **Continue learning from the saved file** using `load_state=`, optionally overwriting the same file via `save_state=`.
5. **Load the file into a `ModelBank`** with `rp.ModelBank.load(path)`, or round-trip raw bytes with `rp.ModelBank.load_bytes`.

This example saves state from a query, serves from it, continues learning on `later`, and round-trips through bytes (using `lf` and `later` from [Example data](../EXAMPLE-DATA.md)):

```python
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0)
lf.rheon.fit_predict([spec], save_state="bank.state").sink_parquet("fitted.parquet")             # fit and save after final row
served = later.rheon.predict("bank.state").collect()                                             # score without learning
later.rheon.fit_predict(load_state="bank.state", save_state="bank.state").sink_parquet("more.parquet")  # resume and overwrite
bank = rp.ModelBank.load_bytes(rp.ModelBank.load("bank.state").save_bytes(), specs=[spec])         # round-trip raw state bytes
```

For overlapping inputs and load error handling, see [Resume from a saved state](resume-from-a-saved-state.md). For frozen scoring, see [Serve from a saved state](serve-from-a-saved-state.md).

## Give each day's input its own state file

**Stopping a query early or hitting an error inside the bank leaves `save_state` untouched, whereas a downstream failure after the bank can still write `save_state` on Polars 1.x.** For example, a full disk during `sink_parquet` can fail after the bank has finished and already written the state file ([The one gap](../explanation/state-and-resuming.md#the-one-gap-a-failure-after-the-bank)).

To keep saved states strictly synchronized with committed outputs, either use the command line (which saves state only after committing its output file) or give each day's run a dated state file:

1. **Write each day's state to a dated filename in `save_state=`,** such as `bank-2024-01-02.state`.
2. **Load yesterday's file in `load_state=` and save today's to a new file.** If today's run fails downstream, re-running it still loads yesterday's intact state.

This pattern runs two consecutive days into separate state files (using `lf` and `later` from [Example data](../EXAMPLE-DATA.md)):

```python
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0)
(lf.rheon.fit_predict([spec], save_state="bank-2024-01-02.state")   # day 1 gets its own state file
   .sink_parquet("fitted-2024-01-02.parquet"))
(later.rheon.fit_predict(load_state="bank-2024-01-02.state",        # day 2 loads day 1's state
                          save_state="bank-2024-01-03.state")        # and saves to a new dated file
   .sink_parquet("fitted-2024-01-03.parquet"))                       # rerunning day 2 reloads day 1 cleanly
```

## Save from the command line

The `rheon` command line commits its output file before writing state, so a failed run never advances the state past missing output.

1. **Pass `--save-state <path>`** (or set `save_state` in TOML) to write the final state.
2. **Pass `--load-state <path>` on the next run** to continue learning.

See [Run a bank from the command line](run-a-bank-from-the-command-line.md) for full examples and outputs.

## Which builds load the file

**From 1.0 onward, a state saved by 1.0 or later loads in every later release (1.x and 2.x alike).** States saved by 0.13.0 or earlier are refused and must be refitted from input. A [window run](../GLOSSARY.md#fitting-a-model) (`with_windows`) keeps its own state format ([Resume a window run](resume-a-window-run.md)), and multi-stage pipelines can save every stage atomically in one file with `rp.stream.save_checkpoint` ([Checkpoint a pipeline of stages](checkpoint-a-pipeline-of-stages.md)). See [Why a state loads in later versions](../explanation/state-and-resuming.md#why-a-state-loads-in-later-versions) for exact forward-compatibility guarantees.

**Export state as JSON when another language or tool needs to inspect it without rheon.** `bank.write_json()` writes everything `save()` stores in standard JSON ([Read a state without this library](read-a-state-without-this-library.md)).

## Key parameters

Control atomic file persistence, spec validation, in-memory byte round-trips, and resource limits when saving or loading bank state with these parameters:

| parameter | default | effect |
|---|---|---|
| `save_state` (`.rheon.fit_predict`) | `None` | Path written atomically after the bank processes the final row of the query. |
| `load_state` (`.rheon.fit_predict`) | `None` | Path loaded at query construction to resume learning; may match `save_state` to overwrite in place. |
| `specs` (`ModelBank.load`, `load_bytes`) | `None` | Optional list of expected specs; raises an error if the saved file's embedded specs differ. |
| `threads` / `max_total_bytes` (`ModelBank.load`) | `None` / `None` | Overrides the thread pool size and bank-wide byte cap on the reloaded `ModelBank`. |
| `bank.save_bytes()` / `ModelBank.load_bytes(blob)` | — | Serializes and reloads the exact checksummed state envelope in memory (for databases, Redis, or object stores). |
| `bank.write_json(path)` | — | Exports full state as plain JSON for inspection outside rheon. |

## Check that it worked

**Reload the file with `rp.ModelBank.load` and inspect its summary.** Because every state file embeds its [specs](../GLOSSARY.md#the-model-bank-and-what-it-reads), the path alone suffices. This check verifies `bank-2024-01-02.state` and `bank-2024-01-03.state` created in [Give each day's input its own state file](#give-each-days-input-its-own-state-file) from [Example data](../EXAMPLE-DATA.md):

```python
for day in ["2024-01-02", "2024-01-03"]:
    print(day, rp.ModelBank.load(f"bank-{day}.state"))   # prints specs, active groups, and total rows fed
```

```text
2024-01-02 ModelBank(['ridge'], groups=1, rows_fed=400)
2024-01-03 ModelBank(['ridge'], groups=1, rows_fed=800)
```

Day 2's state reflects all 800 rows across both days, while day 1's state stays untouched at 400 rows. See [Inspect a bank](inspect-a-bank.md) to read coefficients, diagnostics, and group clocks from a loaded bank.

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` refusing a state saved by an older or newer version | files from 0.13.0 or earlier are unsupported, and newer release formats need the newer build | refit pre-1.0 states from input, or upgrade rheon before loading states from a newer release |
| `ValueError` saying specs do not match the saved file | the `specs=` passed to `ModelBank.load` differ from the specs embedded in the file | omit `specs=` to load embedded specs, or align your spec list with the saved bank |
| `save_state` updated even though `sink_parquet` failed on Polars 1.x | the bank finished before the downstream sink failed | write to a dated `save_state` filename per run, or run via the `rheon` command line |
| `ValueError` loading a `.rheon.with_windows` file via `ModelBank.load` | window runs use a distinct state format from bank states | pass window state files to `.rheon.with_windows(..., load_state=...)` instead |

When a pipeline combines `.rheon.with_windows` and a bank, save every stage atomically via `rp.stream.save_checkpoint` ([Checkpoint a pipeline of stages](checkpoint-a-pipeline-of-stages.md)). To inspect state outside rheon, export JSON via [Read a state without this library](read-a-state-without-this-library.md).

## Next steps

Extend this workflow with these related guides and references:

- [Resume from a saved state](resume-from-a-saved-state.md) — continue learning cleanly across files and handle overlapping timestamps.
- [Serve from a saved state](serve-from-a-saved-state.md) — score live rows with `.rheon.predict` without mutating learned state.
- [Checkpoint a pipeline of stages](checkpoint-a-pipeline-of-stages.md) — persist window operators and banks atomically in one file.
- [State and resuming](../explanation/state-and-resuming.md) — checksum envelopes, atomic write guarantees, and forward-compatibility rules.
