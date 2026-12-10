<!-- kind: how-to -->
# Checkpoint a pipeline of stages

Save chained stateful stages — such as `.rheon.with_windows` followed by a model bank — in one atomic checkpoint with `rp.stream.save_checkpoint`. Restore every stage together with `rp.stream.load_checkpoint` so all stages resume from the exact same row.

## Prerequisites

Prepare rheon, a stream split cleanly between timestamps, and stateful stages that support `save_state` / `load_state`:

- rheon installed with Polars, plus NumPy for the recipe below (which generates its own synthetic Parquet files).
- A stream partitioned into sequential files (for example one file per day), each starting strictly after the previous file's last [clock](../GLOSSARY.md#time) value.
- Two or more stateful stages: `.rheon.with_windows` ([Resume a window run](resume-a-window-run.md)), a model bank ([Resume from a saved state](resume-from-a-saved-state.md)), `rp.stream.merge`, `rp.stream.bars`, or `rp.stream.refresh_time`.

## Save every stage in one file

Saving stages into separate files creates a race window: a crash between two saves leaves one stage on today's file and another on yesterday's. `save_checkpoint` bundles every stage into one file, writes to a temporary sibling, flushes it to disk, and renames it atomically. Readers therefore see either the complete old checkpoint or the complete new one.

1. **Configure each stage with its own temporary `save_state=` path** in the query chain.
2. **Execute the query, then call `rp.stream.save_checkpoint(path, stages)`.** Pass a `dict` mapping each stage name to a state file path, a `ModelBank`, or raw state bytes.
3. **Reload all stages at once on the next file with `rp.stream.load_checkpoint(path)`,** which returns a `dict` mapping each stage name to its raw state bytes in saved order.
4. **Pass each stage's bytes to its loader:** stream operators (`with_windows`, `merge`, `bars`, `refresh_time`) accept raw bytes directly in `load_state=`, and a bank loads them via `rp.ModelBank.load_bytes(blob)` passed into `.rheon.fit_predict(load_state=...)`.
5. **Commit upstream queue offsets (such as Kafka) only after `save_checkpoint` returns.** On macOS and Linux, `save_checkpoint` flushes the parent directory after renaming (and on Windows requests write-through rename), ensuring the checkpoint survives power loss before offsets advance.

This recipe runs a two-stage pipeline (`with_windows` feeding `ewridge`) across two daily Parquet files, saving and reloading both stages atomically through `run.checkpoint`:

<details>
<summary>Generate synthetic input data (<code>day1.parquet</code>, <code>day2.parquet</code>)</summary>

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl

# Generate 4,000 rows spaced 2 s apart where y follows the trailing 10-row mean of x.
rng = np.random.default_rng(21)
n = 4_000
ts = [datetime(2024, 5, 2, 9, 30) + timedelta(seconds=2 * i) for i in range(n)]
x = rng.normal(0, 1, n)
y = 0.5 * np.convolve(x, np.ones(10) / 10)[:n] + rng.normal(0, 0.1, n)
# Split into two daily Parquet files.
rows = pl.DataFrame({"ts": ts, "x": x, "y": y})
rows.head(2_000).write_parquet("day1.parquet")
rows.slice(2_000).write_parquet("day2.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Define the two stateful stages: an EWMA feature followed by a ridge regression.
windows = dict(x_mean=rp.ops.ewm_mean("x", half_life="10s"), clock="ts", gap_cap="1m")
specs = [rp.spec.ewridge("ridge", targets=["y"], features=["x_mean"], clock="ts", half_life="10m", gap_cap="1m")]

def run_part(path, stages=None):
    """One part of the stream through both stages, resumed from the checkpoint's stages."""
    out = (
        pl.scan_parquet(path)
        .rheon.with_windows(**windows, save_state="windows.state",                   # stage 1 save path
                            load_state=None if stages is None else stages["windows"])  # raw bytes accepted directly
        .rheon.fit_predict(specs, save_state="bank.state",                            # stage 2 save path
                           load_state=None if stages is None else rp.ModelBank.load_bytes(stages["bank"]))  # load bank from bytes
        .collect()
    )
    rp.stream.save_checkpoint("run.checkpoint", {"windows": "windows.state", "bank": "bank.state"})  # bundle both atomically
    return out

# Run day 1, reload the checkpoint, and continue on day 2.
first = run_part("day1.parquet")
stages = rp.stream.load_checkpoint("run.checkpoint")    # fresh process resumes here
print(list(stages))
second = run_part("day2.parquet", stages)

# Verify exact parity against one uninterrupted pass over both files.
one = pl.concat([pl.scan_parquet("day1.parquet"), pl.scan_parquet("day2.parquet")]).rheon.with_windows(
    **windows
).rheon.fit_predict(specs).collect()
both = pl.concat([first, second])
print(f"{first.height} rows, then {second.height}")
print("same features:", both["x_mean"].equals(one["x_mean"]))
print("same predictions:", both["ridge"].struct.field("pred_y").equals(one["ridge"].struct.field("pred_y")))
```

```text
['windows', 'bank']
2000 rows, then 2000
same features: True
same predictions: True
```

The checkpointed two-part run matches one uninterrupted pass bit for bit on both features and predictions. As with any multi-chunk run, `coef` appears on each chunk's last row unless you fix its cadence with `coef_every`.

**Exchange checkpoints seamlessly with Rust programs.** The `rheon-bank` crate exposes `checkpoint::load`, `checkpoint::save`, and `checkpoint::bytes` alongside `Bank::load_bytes`, allowing pipelines to hand off between Python and Rust at any checkpoint ([Run a bank from Rust](run-a-bank-from-rust.md)).

## Key parameters

Bundle, reload, and wire per-stage states across chained operators with these parameters:

| parameter | default | effect |
|---|---|---|
| `path` (`save_checkpoint`) | required | Destination checkpoint path written via a temporary sibling, flushed, and renamed atomically. |
| `stages` (`save_checkpoint`) | required | Mapping from stage names to state file paths, `ModelBank` instances, or raw state bytes. |
| `source` (`load_checkpoint`) | required | Checkpoint path or raw bytes; returns a `dict[str, bytes]` preserving the saved stage order. |
| `save_state` (stage operators & `fit_predict`) | `None` | Temporary file path where each stage writes its end-of-part state for bundling. |
| `load_state` (stage operators & `fit_predict`) | `None` | Prior stage state: stream operators accept raw bytes directly, while `.rheon.fit_predict` takes `rp.ModelBank.load_bytes(blob)`. |

## Check the result

**Concatenate the multi-part outputs with `pl.concat` and verify exact equality against one uninterrupted pass** on a sample small enough to run both ways.

| what you see | what it means | what to do |
|---|---|---|
| file is not a checkpoint (names actual kind) | `load_checkpoint` was passed a single stage's state file | pass the checkpoint path, or load the state file directly in its stage |
| stage state is damaged or is itself a checkpoint | invalid bytes or nested checkpoint passed to `save_checkpoint` | pass each stage's own saved state file, `ModelBank`, or bytes |
| checkpoint written by a newer version | reading process runs an older rheon release | upgrade rheon where the checkpoint is loaded |
| `with_windows` `load_state` reports mismatched formulas | resumed call changed formulas or clock keywords | pass identical `with_windows` arguments on every part |
| `OSError` noting checkpoint is in place but not known to survive power loss | filesystem could not flush the directory after renaming | defer committing input offsets until a subsequent checkpoint succeeds |

For a single-stage pipeline containing only a model bank or only `.rheon.with_windows`, skip checkpoint bundling and use `save_state=` and `load_state=` directly as in [Resume from a saved state](resume-from-a-saved-state.md) or [Resume a window run](resume-a-window-run.md).

## Next steps

Extend this workflow with these related guides and references:

- [Resume from a saved state](resume-from-a-saved-state.md) — continue a standalone model bank across files and handle overlapping timestamps.
- [Resume a window run](resume-a-window-run.md) — save and restore `.rheon.with_windows` state on its own.
- [Run a bank from Rust](run-a-bank-from-rust.md) — load the same checkpoint file in Rust via `rheon_bank::checkpoint::load`.
- [State and resuming](../explanation/state-and-resuming.md) — how state serialization preserves bit-exact parity across chunk cuts and resets.
- [`save_checkpoint`](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.save_checkpoint) and [`load_checkpoint`](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.load_checkpoint) API references — full parameter signatures and error classes.
