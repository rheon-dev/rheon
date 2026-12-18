<!-- kind: reference -->
# Saved states: what each step guarantees

Every step of saving, inspecting, serving, and resuming a [model bank](GLOSSARY.md#the-model-bank-and-what-it-reads) carries explicit guarantees, backed by measured Polars execution behavior. A model bank fits a set of models across the same rows, and its [state](GLOSSARY.md#saving-and-serving) captures everything those models have learned. You can save that state to disk and reload it later to inspect parameters, [serve](GLOSSARY.md#saving-and-serving) predictions without further learning, or resume fitting on new data. A [window run](GLOSSARY.md#fitting-a-model) (`rp.stream.with_windows`), a `rp.stream.refresh_time` run, and a multi-stage checkpoint each save their own state format with corresponding resume rules.

For step-by-step instructions or conceptual background, start with the matching guide:

| goal | guide |
|---|---|
| fit a bank, save its state, and serve new rows in a new process | [Fit, save and serve a model bank](tutorials/fit-save-and-serve.md) |
| save a state from a query, a `ModelBank`, or the command line | [Save a state](how-to/save-a-state.md) |
| resume fitting from a saved state, including overlapping inputs | [Resume from a saved state](how-to/resume-from-a-saved-state.md#resume-on-input-that-overlaps-the-state) |
| understand what state holds, exact resume, and post-bank error edge cases | [A bank's state and resuming it](explanation/state-and-resuming.md) |

## The workflow in four steps

A saved bank state is byte-for-byte identical regardless of how you produce it: a Polars query, the `rheon` command line, and a `ModelBank` fed the same chunks all write the exact same bytes. Queries and eager frames use `load_state` and `save_state`, matching the TOML config keys. The command line exposes `--load-state` and `--save-state`, while `ModelBank` provides `load` and `save`.

```text
  fit & save               inspect (no input rows)
  fit_predict(...,   --->  ModelBank.load(path)
    save_state=p)            .coef(), .last_row(), .summary(), .describe(), .gram()
        |
        +---> serve frozen (state never changes)
        |       lf.rheon.predict(p)  /  rheon --load-state p --predict
        |
        +---> resume & replace state on new rows
                lf.rheon.fit_predict(load_state=p, save_state=p)
                rheon --load-state p --save-state p
```

### Each step, and what it guarantees

Each lifecycle step maps directly between Python and the command line, backed by the Polars execution facts documented in [The rules, and the evidence for each](#the-rules-and-the-evidence-for-each):

| step | in Python | on the command line | what it guarantees |
|---|---|---|---|
| **1. Fit and save state** | `lf.rheon.fit_predict([spec], save_state="ridge.state")` | `save_state` in TOML, or `--save-state` | writes the full state atomically once the bank finishes its last row; repeated runs of the same query produce identical bytes |
| **2. Inspect state** | `rp.ModelBank.load(path)` restores the `ModelBank`, exposing `coef()`, `last_row()`, `summary()`, `describe()`, `gram()`, and other inspection methods. Use `save_bytes()` / `load_bytes()` for non-file storage | | inspects parameters and history without reading any data rows |
| **3. Serve without learning** | `lf.rheon.predict("ridge.state")` | `rheon --load-state p --predict` (rejects `--save-state`) | predicts every row from the frozen state without mutating it, giving identical predictions across repeated runs and any thread count |
| **4. Resume fitting** | `lf.rheon.fit_predict(load_state="ridge.state", save_state="ridge.state")` | `rheon --load-state p --save-state p` | resumes at the next row and replaces the state file. Specs are loaded from the file; an unreadable `load_state` or mismatched specs raise `ValueError` before reading any row. Overlapping inputs are refused by default; use [`skip_learned`](how-to/resume-from-a-saved-state.md#resume-on-input-that-overlaps-the-state) to drop already-processed rows |

### What a saved bank carries

**A saved state stores everything the next row needs and nothing that can be recomputed.** Specifically, the file stores every spec together with per-spec, per-group state:

| stored component | why the next run needs it |
|---|---|
| model parameters, stream clock state, and diagnostic state | continues at the next row identically to an uninterrupted run |
| buffered rows waiting on an `embargo` or `label_clock` | learns each held row as soon as its target matures |
| open windows and buffered rows for each [formula target](GLOSSARY.md#fitting-a-model) | resumes with active forward windows intact, learning each row once its window closes and its embargo expires |
| unread closed-group rows | preserves pending rows so `closed_groups()` still returns them after reload |
| pinned resolved defaults (schema 74+) | records all thirty-seven resolved spec, model, and diagnostic defaults (thirty-six before schema 75) so future minor-release default changes apply only to newly constructed banks ([State files across releases](VERSIONS.md#state-files-across-releases)) |

This recipe saves two specs mid-stream: `late` holds each row under a 50-unit `embargo`, and `window` predicts a 20-unit forward target whose windows are still open at the split point. Resuming on the second file reproduces an uninterrupted pass with zero difference:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Generate a synthetic stream and split it into two files at row 1,500.
rng = np.random.default_rng(3)
x0, x1, noise = rng.standard_normal((3, 2_000))
stream = pl.DataFrame({"t": np.arange(2_000.0), "x0": x0, "x1": x1,
                       "y": 0.5 + 1.5 * x0 - 2.0 * x1 + 0.1 * noise})
stream.head(1_500).write_parquet("2025.parquet")
stream.tail(500).write_parquet("2026.parquet")
# Define two specs that buffer state: an embargoed target and a forward-looking window target.
clock = dict(clock="t", gap_cap=300.0, half_life=600.0)
late = rp.spec.ewridge("late", targets=["y"], features=["x0", "x1"], embargo=50.0, **clock)     # hold each row 50 clock units before learning
y_ahead = rp.ops.ewm_mean("y", half_life=10.0, window_size=20.0, reverse=True).alias("y_ahead")                   # forward 20-unit decayed mean of y
window = rp.spec.ewridge("window", targets=[y_ahead], features=["x0", "x1"], embargo=20.0, **clock)
specs = [late, window]

# Fit and save on the first file, resume on the second, and compare against a single uninterrupted pass.
pl.scan_parquet("2025.parquet").rheon.fit_predict(specs, save_state="carry.state").sink_parquet("2025_scored.parquet")
resumed = pl.scan_parquet("2026.parquet").rheon.fit_predict(load_state="carry.state").collect()
one_run = rp.ModelBank(specs).fit_predict(stream).tail(500)
for name, target in [("late", "y"), ("window", "y_ahead")]:
    difference = (resumed[name].struct.field(f"pred_{target}") - one_run[name].struct.field(f"pred_{target}")).abs().max()
    print(f"{name}: largest difference from one run {difference}")
```

```text
late: largest difference from one run 0.0
window: largest difference from one run 0.0
```

**Formula-target embargo rules differ when predictions are discarded.** Because `lf.rheon.fit_predict(save_state=...)` emits predictions, it refuses any embargo shorter than the target's lookahead window. By contrast, `ModelBank.fit` and `rheon --no-output` emit no predictions, so both accept any embargo length.

**All four state formats share one verified envelope that rejects corruption upfront.** Bank states, window-run states, `rp.stream.refresh_time` states, and pipeline checkpoints are each serialized as a single MessagePack map. The first three entries identify the file: `magic` (always `"rheon-state"`), `kind` (`"bank"`, `"windows"`, `"refresh_time"`, or `"checkpoint"`), and `version` (the schema version for that kind; for bank files, `rheon.schema_version()`). The final entry is `checksum`, the 64-bit xxh3 hash of all preceding bytes.

Before decoding any payload, the loader verifies the checksum and reads those header entries from the opening bytes regardless of file size. Truncated or altered files are rejected immediately instead of silently corrupting predictions or crashing later. Mismatched kinds (such as passing a window state to `ModelBank.load`) are rejected by kind name, and newer schema versions are rejected by version number. Legacy files saved before the shared envelope begin with kind-specific magic strings (`polars-online-bank`, `polars-online windows`, and `polars-online refresh_time`) and still load transparently. Note that bank files at schema 70 or earlier, window states at version 10 or earlier, and `refresh_time` states at version 1 or 2 carry no checksum.

**Every release from 1.0 onward loads all 1.0+ bank states, including formula targets and their open windows.** Pre-1.0 (0.x) files are refused and must be refitted from their input data ([Why a state loads in later versions](explanation/state-and-resuming.md#why-a-state-loads-in-later-versions)). Any state saved by the current release resumes bit-for-bit identically to an uninterrupted run. For models under a hard window saved by 1.2.0 or earlier, the loaded state reproduces its saved first read. Once a post-load snapshot forms the hard window's edge, outputs continue within 1e-12 rather than bit-for-bit because those older states did not record per-row decay factors. Other historical schema transitions document any tolerance notes in [CHANGELOG](../CHANGELOG.md).

## A window run's state

**Window runs buffer unresolved rows, so resuming requires stricter input checks than a bank.** Calling `rp.stream.with_windows(..., save_state=)` stores each operator's running sums plus every row still waiting for a forward window to close. Loading that state with `load_state=` emits those buffered rows before advancing into new input. When a run stops early under a slice such as `head(n)`, it reads past the last emitted row to resolve forward windows. To handle slicing safely, the state also records how many rows it consumed along with the input's first row and trailing read rows. See [Resume a window run](how-to/resume-a-window-run.md) for runnable recipes covering next-file resume, sliced resume, and refusals.

Every resume case and its test coverage are summarized here:

| resumed input | behavior | verified by |
|---|---|---|
| next file after an unsliced run | emits buffered rows first, then continues seamlessly | `test_a_save_and_load_at_every_row_is_one_run`, `test_a_state_saved_under_a_slice_skips_nothing_of_another_input` |
| input starting at the last read stamp (unsliced, no new session) | refused because repeated rows at that stamp would emit twice | `test_an_unsliced_state_refuses_an_input_that_repeats_its_last_row`, `an_unsliced_state_refuses_an_input_at_the_last_stamp_it_read` |
| same input after a sliced run | skips already-consumed rows so chained slices match one run across chunk sizes of 1, 7, and 100,000 rows | `test_a_state_saved_under_a_slice_resumes_on_the_same_input`, `test_a_state_saved_under_a_slice_resumes_alike_at_any_chunk_size` |
| next file after a sliced run (first row steps forward or opens a new session) | skips nothing and emits rows still buffered from the previous file | `test_a_sliced_run_on_the_next_file_resumes_with_the_first_files_rows_held`, `test_a_sliced_state_takes_a_new_start_by_the_policys_word_for_the_next_file` |
| input starting at the last read stamp or stepping back against the clock policy | refused as `another input` | `test_a_next_file_starts_after_the_last_stamp_the_state_read`, `test_a_state_saved_under_a_slice_refuses_another_input` |
| different input with a matching start or ending before consumed rows | refused by comparing boundary rows where the slice cut occurred (with or without a clock column) | `test_a_state_saved_under_a_slice_refuses_another_input`, `test_a_sliced_state_that_holds_no_rows_knows_its_input_by_its_last_row` |
| input without a clock column and without a new session | refused because a row-count clock advances on every row | `test_without_a_clock_the_next_file_begins_with_a_new_session` |
| mismatched version or damaged file | refused by version number or reported as damaged | `test_a_windows_state_of_another_version_is_refused_by_its_version`, `test_a_damaged_windows_state_says_so` |

The windows state is version 16, and this build also loads the versions earlier releases wrote, 9, 10 and 15, transparently. Versions 11 to 14 were written only by development builds between two releases; no release wrote them, so this build refuses a state of those versions by its number rather than read it through a loader no saved release state exercises. The changes between the versions:

- **Version 15 → 16:** adds the carried cross-sections (`carry=True` on `cross_mean`, `cross_std`, `cross_quantile` and `cross_rank`, and `cross_min` and `cross_max`); a version 15 state holds none and loads unchanged.
- **Version 14 → 15:** removes the placeholder one-row sum used when a call contained only row operators (`increment`, `tick_sign`, `run_length`, `clock_lag`, `clock_drift`, or `clock_step`); version 14 states strip it on load.
- **Version 13 → 14:** adds `invert`, row-operator state (`run_length`, `clock_lag`, `clock_drift`, `clock_step`), and `stl`/`mstl` rings.
- **Version 12 → 13:** adds `rolling_max` and `rolling_min`.
- **Version 11 → 12:** wraps version 11 inside the shared `"rheon-state"` envelope.
- **Version 10 → 11:** adds the trailing checksum.
- **Version 9 → 10:** adds quantile operators.

Each release ships backward-compatible loaders tested against frozen fixtures of every prior version a release wrote, including embedded formula trees. Because a bank file embeds a windows state for every formula target, a Rust test locks both version numbers together so windows format changes cannot bypass bank versioning. A saved window state resumes only the exact operator call that created it (`test_a_state_resumes_only_its_own_call`). Two limits noted in `with_windows`' docstring still apply. A clock that resets daily requires a session column, and a different input whose boundary rows match the saved cut point is treated as the same input.

## A `refresh_time` run's state

**`rp.stream.refresh_time` resumes cleanly on the rows following the last tick it consumed.** Under a slice, the operator stops at the exact tick that completed the last emitted point, keeping state identical across any chunk size. When `pairs=True`, a single tick can complete multiple pair refresh points simultaneously. If a slice cuts through those points, the remaining points are stored in state and emitted first upon resuming, reproducing one continuous run. Any row arriving earlier than a group's saved clock is refused as a backward clock step.

The `refresh_time` state is version 3 inside the checksummed envelope, and this build also loads pre-envelope versions 1 and 2. Runs configured with `age=True` additionally store each series' latest tick timestamp since the previous refresh point so resumed runs report accurate ages across the save boundary. States saved with `age=True` load only into `age=True` runs, and states saved without `age=True` load only into runs without it.

## A pipeline checkpoint

**Multi-stage pipelines save all stage states together in one atomic file.** A streaming pipeline combining `refresh_time`, `with_windows`, and a model bank maintains three separate states. Saving them to separate files risks partial failure between writes, leaving stages misaligned on disk so an external stream processor cannot commit offsets to one consistent point. Calling `rp.stream.save_checkpoint(path, stages)` accepts named stages — each supplied as a `ModelBank`, raw state bytes, or a state file path — and writes them as one `"checkpoint"` file. Each stage retains its exact underlying state bytes, and `rp.stream.load_checkpoint` returns those byte payloads by name in insertion order. Reload each stage with its native loader: `ModelBank.load_bytes` for banks, and `load_state=` (which accepts bytes as well as paths) for window runs and refresh grids.

| guarantee | mechanism |
|---|---|
| readers see either the old checkpoint or the new one, never a partial write | writes to a sibling temporary file beside `path`, flushes file data to disk, and atomically renames it over `path` |
| on macOS and Linux, a completed save survives power loss so offsets can be committed afterward | flushes the parent directory after renaming so the directory entry reaches disk. Because Windows lacks directory fsync, it requests `MOVEFILE_WRITE_THROUGH` on the rename. Filesystems that refuse write-through or directory fsync still never leave partial files, though a sudden power loss can revert to the previous checkpoint |
| failed saves preserve the previous checkpoint intact | never removes the destination before renaming, opens the parent directory upfront, and rejects invalid inputs (empty stages, duplicate names, or invalid/corrupt states) before writing anything. If the post-rename directory flush fails, the error explicitly notes that the new file is in place on disk though durability is unconfirmed |
| temporary file locks on Windows do not break saves | Windows rejects renames over files briefly opened without delete sharing (such as by antivirus scanners or search indexers), so the rename retries for roughly one second before failing |
| every stage remains forward-compatible across future releases | each stage embeds its native state bytes verbatim and decodes through its own versioned loader |

Because checkpoints wrap arbitrary stage payloads, any new stateful operator added to rheon fits into the same `"checkpoint"` container without changing the checkpoint layout.

## The rules, and the evidence for each

Every Polars query guarantee rests on how Polars executes a Python IO source — the underlying reader `lf.rheon.fit_predict` uses to stream rows through a model bank. Because Polars does not formally document these behaviors, `scripts/io_source_semantics.py` measures each one directly on py-polars 1.34.0, 1.38.1, and 1.44.1 using an instrumented source. Every guarantee is also enforced continuously in `tests/test_frame.py` on a 3-group, 1,000-row-per-group bank processed in 250-row chunks:

| guarantee | underlying Polars behavior | verification in `tests/test_frame.py` |
|---|---|---|
| `save_state` writes atomically only after the bank consumes its last requested row (end of input or `head(n)`), never on abandoned loops or bank errors | stopping a `collect_batches` loop leaves the Python source suspended rather than exhausted, so only clean completion triggers the write | breaking out of `collect_batches` writes no file, and a bank error at row 700 writes no file |
| repeated query executions produce identical state bytes; reusing a saving query twice executes the bank twice, whereas a non-saving query may be shared by Polars | reusing a lazy query (`lf.join(lf)`, `pl.concat([lf, lf])`, or `pl.collect_all` across two `sink_parquet` calls) executes its source concurrently on two threads | all three patterns run on two threads and leave a state file byte-identical to a single `ModelBank` pass |
| `load_state` and `predict(path)` load the file at query construction time, so repeated runs stay consistent | concurrent executions can overlap writes, so reading state at execution time could observe a concurrent overwrite | overwriting a state file after building a query leaves subsequent runs producing the exact same output frame |
| the bank consumes only the rows the query pulls | Polars pushes `head(n)` down to the source as a row limit, whereas `sort().head(n)` must consume every row first | `head(613)` writes the exact 613-row state byte for byte, while `sort().head(5)` writes the full-stream state |
| `predict` rejects `save_state` (matching `rheon --predict`) because serving does not learn | | `predict(save_state=...)` raises an error |
| errors raised after the bank still write `save_state` on py-polars 1.x, and on 2.0 when the stream finishes before the error propagates ([the one gap](explanation/state-and-resuming.md#the-one-gap-a-failure-after-the-bank)) | Polars can drain the source before reporting a downstream stage failure | a failing cast after the bank leaves a state file byte-identical to the full stream |
| constructing or inspecting a query writes nothing | `collect_schema()` and `explain()` inspect query metadata without executing the Python source | instrumented source run count remains at 0 |

**Constructing a query writes nothing, and every execution of that query yields identical state.** Because `save_state` runs only on execution and `load_state` reads at construction time, running a query twice writes identical bytes, and slicing with `head(n)` saves the exact state after `n` rows:

```python
from pathlib import Path

import numpy as np
import polars as pl

from rheon import polars as rp

# Write a synthetic stream to Parquet so the lazy query scans it from disk.
rng = np.random.default_rng(3)
x0, x1, noise = rng.standard_normal((3, 2_000))
pl.DataFrame({"t": np.arange(2_000.0), "x0": x0, "x1": x1,
              "y": 0.5 + 1.5 * x0 - 2.0 * x1 + 0.1 * noise}).write_parquet("stream.parquet")
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0)

# Build the query without executing it yet; no state file is written.
query = pl.scan_parquet("stream.parquet").rheon.fit_predict([spec], save_state="run.state")
print(f"after building the query, the file exists: {Path('run.state').exists()}")
# Execute twice to verify byte-identical state, then slice to 100 rows.
query.collect()
first = Path("run.state").read_bytes()
query.collect()
print(f"two runs, the same bytes: {Path('run.state').read_bytes() == first}")
query.head(100).collect()
print(f"under head(100), the state has been fed {rp.ModelBank.load('run.state').rows_fed} rows")
```

```text
after building the query, the file exists: False
two runs, the same bytes: True
under head(100), the state has been fed 100 rows
```
