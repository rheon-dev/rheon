<!-- kind: explanation -->
# A bank's state and resuming it

Saving a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) and reloading it later lets you carry state across days, worker hand-offs, or machines. A model bank fits one model for each [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) and [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) (`group=`). This guide explains what a saved state contains, why resumed runs match uninterrupted passes bit for bit, how cross-OS and cross-version loading behave, and how to avoid the one failure gap in Polars queries.

**A bank's [state](../GLOSSARY.md#saving-and-serving) stores everything it has learned plus everything still in flight — unreleased delayed rows and unread [closed groups](../GLOSSARY.md#saving-and-serving).** Resuming on the same build and OS continues bit for bit as if the run never stopped. You can save and reload state for three distinct workflows:

| workflow | API call | guarantee |
|---|---|---|
| [resume](../GLOSSARY.md#saving-and-serving) | `rp.ModelBank.load(path)`, or `load_state=` on a Polars [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) (`LazyFrame`) | next row learns identically to an uninterrupted pass |
| [serve](../GLOSSARY.md#saving-and-serving) | `bank.predict(frame)`, or a query's `rheon.predict(path)` | predicts strictly from frozen state without mutating it ([How each kind of row is served](../how-to/serve-from-a-saved-state.md#how-each-kind-of-row-is-served)) |
| inspect elsewhere | `bank.write_json()` | exports everything `save` writes as human-readable JSON |

For step-by-step commands in Python and on the [command line](../GLOSSARY.md#saving-and-serving) (`rheon`), see [Resume from a saved state](../how-to/resume-from-a-saved-state.md) and [Saved states](../STATE-WORKFLOW.md).

## A save is a chunk's end

**To the models, saving and reloading state is indistinguishable from crossing a chunk boundary.** A bank consumes streams in [chunks](../GLOSSARY.md#the-model-bank-and-what-it-reads) and never lets chunk edges alter math ([Chunk invariance and streaming](chunk-invariance-and-streaming.md)). A state file serializes the exact boundary payload carried between chunks — nothing less, and nothing that can be recomputed:

```text
  Process 1:  chunk 1 ──► chunk 2 ──► save("bank.state")   [atomic temp-file + rename]
                                            │
         payload: model sums/params + clocks + diagnostics + embargo/window buffers + closed groups
                                            │
  Process 2:  load("bank.state") ──► skip_learned ──► chunk 3 ──► chunk 4   (bit-identical to 1 pass)
```

| stored component | why it is saved |
|---|---|
| per-spec, per-group model state ([running sums](../GLOSSARY.md#fitting-a-model), hard-window snapshots, opening refit buffers), group clocks, and [diagnostic](../GLOSSARY.md#fitting-a-model) memories | resumes on the very next row |
| rows buffered under [`embargo`](../GLOSSARY.md#time) or `label_clock` (per-row target arrival time) | releases and learns each row once its target is known |
| open [formula target](../GLOSSARY.md#fitting-a-model) windows and their buffered rows | resolves targets once windows and embargoes close |
| unread [closed groups](../GLOSSARY.md#saving-and-serving) | preserves completed group rows until `closed_groups()` drains them |

Consequently, pausing and resuming mid-stream reproduces every 64-bit prediction and final state byte of a single uninterrupted run. This snippet streams `df` ([Example data](../EXAMPLE-DATA.md)) across four 100-row chunks with `embargo=5.0` (holding five rows across every save boundary), reloading from bytes on every chunk:

```python
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0,
                       embargo=5.0)   # hold each row 5 clock units before learning
whole = rp.ModelBank([spec])
one_run = whole.fit_predict(df)["ridge"].struct.field("pred_y")

# Stream the same 400 rows in four 100-row chunks, serializing and reloading between chunks.
state, parts = None, []
for chunk in df.iter_slices(100):
    bank = rp.ModelBank([spec]) if state is None else rp.ModelBank.load_bytes(state, specs=[spec])
    parts.append(bank.fit_predict(chunk)["ridge"].struct.field("pred_y"))
    state = bank.save_bytes()   # exact same binary bytes that bank.save writes to disk
print(f"largest difference from one run: {(one_run - pl.concat(parts)).abs().max()}")
print(f"the same state as one run's: {state == whole.save_bytes()}")
```

```text
largest difference from one run: 0.0
the same state as one run's: True
```

## One state file, however the bank is run

**Every execution mode reads and writes the exact same state format, and every file save is atomic.** `ModelBank`, lazy Polars queries, and the command-line tool emit identical bytes for identical streams. Each writes to a temporary file beside the destination, syncs the file, and renames it atomically. A crash mid-write never corrupts or truncates an existing state file. On Unix, `ModelBank.save` and lazy queries do not fsync the parent directory, so power loss right after return can leave the prior file in place until the directory entry reaches disk. The `rheon` command line and `rp.stream.save_checkpoint` also sync the parent directory after each rename (or request write-through rename on Windows). Only the save trigger differs:

| execution mode | save | load | when the file is written |
|---|---|---|---|
| Python `ModelBank` | `bank.save(path)` | `rp.ModelBank.load` | immediately when `bank.save` is called |
| lazy Polars query | `save_state=` | `load_state=` | once the bank receives its last row (end of input or `head(n)` limit) |
| command line (`rheon`) | `--save-state` | `--load-state` | only after the output file is committed durably |

This snippet verifies byte-for-byte identity across `bank.save`, a lazy query's `save_state=`, and `bank.save_bytes()` using `df` and `ticks.parquet` from [Example data](../EXAMPLE-DATA.md):

```python
from pathlib import Path

# Compare saved state bytes produced by ModelBank.save, a lazy query, and save_bytes.
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0)
bank = rp.ModelBank([spec])
bank.fit_predict(df)
bank.save("from_bank.state")                             # save from a ModelBank instance
(pl.scan_parquet("ticks.parquet")                        # stream the exact same rows via a lazy query
   .rheon.fit_predict([spec], save_state="from_query.state")
   .sink_parquet("fitted.parquet"))
print(f"the same bytes: {Path('from_bank.state').read_bytes() == Path('from_query.state').read_bytes()}")
blob = bank.save_bytes()                                 # serialize to in-memory bytes (for databases or object stores)
print(f"as bytes too: {blob == Path('from_bank.state').read_bytes()}")
```

```text
the same bytes: True
as bytes too: True
```

## How large a state grows

**State size stays independent of stream length as long as closed groups are drained.** Because models keep running sums rather than raw observations, state size scales with specs, settings, active groups, and rows currently held for delays or opening [refits](../GLOSSARY.md#fitting-a-model). Completed group rows remain inside the state until `closed_groups()` reads them, so drain `closed_groups()` periodically on long streams. See [Where the memory goes](where-the-time-and-memory-go.md#where-the-memory-goes) for state measurements at 10,000 and 1,000,000 rows.

## Why a state loads on every operating system

**State files store IEEE-754 64-bit floats bit for bit in endian-neutral MessagePack.** A file saved on macOS loads back with identical floating-point bits on Windows or Linux, and reloading and re-saving produces the exact same byte stream on any OS.

**Resuming matches bit for bit on the same OS, and stays within `1e-12 × (1 + |value|)` across operating systems.** Exponential decay, likelihoods, and link functions call platform math libraries (`libm`), whose last ULP can round differently across macOS, Windows, and Linux. Carrying state from macOS to Linux therefore yields macOS bits before the save and Linux bits afterward. Every release verifies cross-OS hand-off by saving a bank containing every model kind on macOS, then resuming it on Windows and Linux. Every resumed output must stay within `1e-12 × (1 + |value|)` of an uninterrupted native run on that OS.

## Why a state loads in later versions

**Every state file carries an explicit kind and format version, and every release loads all 1.x and 2.x formats up to its own.** That backward compatibility covers bank states (including embedded formula-target expressions like `pl.col("x") + 1`), [window run](../GLOSSARY.md#fitting-a-model) states ([Resume a window run](../how-to/resume-a-window-run.md)), `rp.stream.refresh_time` states, and multi-stage pipeline checkpoints ([Saved states](../STATE-WORKFLOW.md#a-pipeline-checkpoint)). Pre-1.0 states (0.13.0 and earlier) are rejected cleanly and require refitting, as is a state written by a development build at a schema no release carried, or a window run's state at a version no release wrote. Any build also refuses files written by a newer format version upfront before reading a row.

**Older states pin omitted defaults to the release that saved them and follow the migration rules in [CHANGELOG](../../CHANGELOG.md).** When a minor release changes a model's default setting, loading a state file saved by an earlier release keeps the default active when that state was saved so resumed runs continue to the bit (see [Reproduce an earlier version's fit](../how-to/reproduce-an-earlier-versions-fit.md)). Whenever a release fixes a model's math, its changelog entry explains how older loaded states continue, along with the maximum expected numerical shift.

## The one gap: a failure after the bank

**In a Polars query, `save_state=` writes as soon as the bank finishes its last input row — which can happen before a downstream step fails.** Abandoning a stream early or hitting an error inside the bank leaves the state file untouched (Polars suspends abandoned queries without feeding the final row). However, Polars 1.x drains the upstream bank completely before surfacing downstream errors like a full disk during `sink_parquet` or a failing cast after the bank. That can overwrite `save_state` with the updated end-of-stream state even though the output file failed or wrote partially.

**Rerunning the same input from that overwritten state cannot replay the lost output.** Re-executing `load_state=p, save_state=p` on the same input feeds rows the saved state already learned. On a clocked spec, every group's clock [steps back](../GLOSSARY.md#time) and triggers a step-back error (unless `restart_after_step_back` resets the model and discards history, or `on_step_back="skip"` drops the rows). Calling `bank.skip_learned` prevents double-learning, but also skips emitting output for those already-learned rows. Without a clock, the rerun silently learns every row twice.

**Polars 2.0 narrows this window, though neither behavior is guaranteed.** Tested with 500-row chunks and a failing downstream cast, Polars 1.44.1 still wrote the state on both 4,000-row and 40,000-row streams. Under the same test, `2.0.0rc1` aborted early enough to skip writing at 40,000 rows, though it still wrote at 4,000 rows. Downstream cancellation timing remains an internal Polars implementation detail.

**Use the command line when state must not advance ahead of durable output.** Two separate files cannot commit in one atomic filesystem operation, especially across different filesystems. Instead, `rheon` commits them in crash-safe order. First, it writes, syncs, and renames the output file (and any `closed_groups` sidecar) and flushes their parent directories. Only then does it write, sync, rename, and flush the parent directory of `--save-state`. On Windows, where directories cannot be synced directly, it requests write-through renames. If the process crashes or power fails before the final step, either both files keep their prior versions or the new output sits on disk beside the prior state. The prior state can be replayed cleanly, and state never advances without durable output on filesystems that honor directory syncs.

**In Polars queries, write dated state files (such as `ridge-2026-01-02.state`) instead of overwriting in place.** Dating each day's state file preserves the previous day's input state for clean retries and leaves an auditable trail ([Resume from a saved state](../how-to/resume-from-a-saved-state.md#resume-in-a-query)).
