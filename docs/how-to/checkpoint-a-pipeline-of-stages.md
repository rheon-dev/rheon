<!-- kind: how-to -->
# Checkpoint a pipeline of stages

This how-to is for anyone whose run chains stages that each keep a state,
such as window features made by `.rheon.with_windows` and a bank fitted on
them, and who resumes the run on each new file. It saves every stage's
state as one file with `rp.stream.save_checkpoint`, and reads them back
with `rp.stream.load_checkpoint`, so the stages always resume from the
same row.

## Prerequisites

These steps need the library and a run of stages that save their state:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to parquet files.
- A stream cut into parts, such as a file a day, each starting after the
  last [clock](../GLOSSARY.md#time) value of the part before.
- Stages that save and load a state: a window run, as [Resume a window
  run](resume-a-window-run.md) shows, a bank, as [Resume from a saved
  state](resume-from-a-saved-state.md) shows, and `rp.stream.merge`,
  `bars` and `refresh_time`.

## Save every stage in one file

Saved as separate files, the states can disagree: a crash between two
saves leaves one stage at the end of today's file and another at the end
of yesterday's. A checkpoint holds every stage's state in one file. It is
written beside its path under another name, flushed to the disk and
renamed over the path. So a reader finds the old checkpoint or the new
one, whole, and never a part of either.

1. **Give each stage's run `save_state=` a file of its own.**
2. **Run the query, then call `rp.stream.save_checkpoint(path, stages)`,**
   with `stages` a `dict` of each stage's name to its state: the path of
   the state file, a `ModelBank`, or a state's bytes.
3. **On the next part, call `rp.stream.load_checkpoint(path)`.** It returns
   a `dict` of each stage's name to its state's bytes, in the order they
   were saved.
4. **Hand each stage its bytes:** a window run takes them as
   `load_state=`, and a bank's go to `rp.ModelBank.load_bytes`, whose bank
   a query's `.rheon.fit_predict` takes as `load_state=`.
5. **If the run reads from a queue such as Kafka, commit the input's
   offsets after `save_checkpoint` returns.** On macOS and Linux the new
   checkpoint then survives a power loss.

This code writes a feature and its target over two files a day apart. The
pipeline adds a decayed mean of the feature, fits a ridge on it, and saves
both stages in one checkpoint after each file:

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl
from rheon import polars as rp

# 4,000 rows two seconds apart: y follows the mean of x's last ten rows.
rng = np.random.default_rng(21)
n = 4_000
ts = [datetime(2024, 5, 2, 9, 30) + timedelta(seconds=2 * i) for i in range(n)]
x = rng.normal(0, 1, n)
y = 0.5 * np.convolve(x, np.ones(10) / 10)[:n] + rng.normal(0, 0.1, n)
# Saved as two days' files.
rows = pl.DataFrame({"ts": ts, "x": x, "y": y})
rows.head(2_000).write_parquet("day1.parquet")
rows.slice(2_000).write_parquet("day2.parquet")

# The two stages: a window feature, then a model that reads it.
windows = dict(x_mean=rp.ops.ewm_mean("x", half_life="10s"), clock="ts", gap_cap="1m")
specs = [rp.spec.ewridge("ridge", targets=["y"], features=["x_mean"], clock="ts", half_life="10m", gap_cap="1m")]

def run_part(path, stages=None):
    """One part of the stream through both stages, resumed from the checkpoint's stages."""
    out = (
        pl.scan_parquet(path)
        .rheon.with_windows(**windows, save_state="windows.state",                   # 1.
                            load_state=None if stages is None else stages["windows"])  # 4.
        .rheon.fit_predict(specs, save_state="bank.state",                            # 1.
                           load_state=None if stages is None else rp.ModelBank.load_bytes(stages["bank"]))  # 4.
        .collect()
    )
    rp.stream.save_checkpoint("run.checkpoint", {"windows": "windows.state", "bank": "bank.state"})  # 2.
    return out

# The first day, then the second resumed from the checkpoint.
first = run_part("day1.parquet")
stages = rp.stream.load_checkpoint("run.checkpoint")    # 3. a new process starts here
print(list(stages))
second = run_part("day2.parquet", stages)

# One run over both files, for comparison.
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

The two parts give the one run's features and predictions to the bit. A
bank's `coef` field differs only where each run writes it, on the last row
of each chunk.

**A Rust program reads the same checkpoint.** The `rheon-bank` crate's
`checkpoint::load` returns each stage's name and bytes, and a bank's stage
loads with `Bank::load_bytes`, so a job can move between Python and Rust
at any checkpoint. [Run a bank from Rust](run-a-bank-from-rust.md) shows
the crate.

## Check the result

**Compare the parts' output, joined with `pl.concat`, with one run over the
whole stream,** as the example does, on a stream small enough to run both
ways.

| what you see | what it means | what to do |
|---|---|---|
| an error that the file is not a checkpoint, naming what it is | `load_checkpoint` was given one stage's state file | give it the checkpoint, or hand the state file to its stage directly |
| an error that a state is damaged or is itself a checkpoint | a stage's state is not one this version saves | give each stage the state file its run wrote |
| an error that the checkpoint was written by a newer version | the reading process runs an older rheon | upgrade rheon where the checkpoint is read |
| an error from a window run's `load_state` that the formulas differ | the resumed run's formulas or clock keywords are not the saving run's | give the same `with_windows` arguments in every part |
| an `OSError` that the new checkpoint is in place but not known to survive a power loss | the folder could not be flushed after the rename | commit the offsets only after a later checkpoint succeeds |

Every parameter is in the docstrings of
[`save_checkpoint`](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.save_checkpoint)
and
[`load_checkpoint`](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.load_checkpoint).
