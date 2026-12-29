<!-- kind: how-to -->
# Resume from a saved state

Load a saved [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) [state](../GLOSSARY.md#saving-and-serving) and continue learning on new rows in Python, a lazy Polars query, or the command line. This guide also covers resuming on input that overlaps rows already learned.

## Prerequisites

Prepare your saved state file and the rows that follow it:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The Python examples read `df` (400 initial rows) and `today` (the next 400 rows on clock `t`), plus `lf` and `later` (lazy queries over `ticks.parquet` and `today.parquet`).
- A [saved state](../GLOSSARY.md#saving-and-serving) written by `bank.save`, a query's `save_state=`, or the command line's `--save-state` ([One state file, however the bank is run](../explanation/state-and-resuming.md#one-state-file-however-the-bank-is-run)).
- Continuation rows whose [clock](../GLOSSARY.md#time) values come strictly after each [group](../GLOSSARY.md#the-model-bank-and-what-it-reads)'s last learned clock. For files that overlap already-learned rows, see [Resume on input that overlaps the state](#resume-on-input-that-overlaps-the-state).
- For command-line examples: the `rheon` binary, [built from the source](../RUNNER.md#building-it-from-source), and `job.toml` from [Run a bank over a file](run-a-bank-from-the-command-line.md#run-a-bank-over-a-file).

## Resume a bank object

Use `ModelBank.load` when your Python code drives chunks directly in memory.

1. **Load the state with `rp.ModelBank.load(path)`.** Pass `specs=[...]` to verify the state matches your expected [specs](../GLOSSARY.md#the-model-bank-and-what-it-reads) (mismatches raise `ValueError`). Pass `max_total_bytes=` if you enforce a bank-wide memory cap, because run-level byte caps are not stored in state files.
2. **Feed continuation rows** via `fit_predict`, `fit`, or `fit_predict_batches`, just like a new bank.
3. **Save again with `bank.save(path)`** to persist the new state.

This example fits `df`, saves state, reloads it, resumes on `today`, and confirms zero numerical difference against one uninterrupted run (using `df` and `today` from [Example data](../EXAMPLE-DATA.md)):

```python
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0)
one_run = rp.ModelBank([spec]).fit_predict(pl.concat([df, today]))   # uninterrupted reference over df + today

# Fit and save state after df.
bank = rp.ModelBank([spec])
bank.fit_predict(df)
bank.save("bank.state")

# Load with spec validation, continue on today, and save again.
loaded = rp.ModelBank.load("bank.state", specs=[spec])
# Feed the next 400 rows.
resumed = loaded.fit_predict(today)
# Persist the new state for the next run.
loaded.save("bank.state")


def pred(out):
    return out["ridge"].struct.field("pred_y")


print(f"largest difference from one run: {(pred(resumed) - pred(one_run.tail(400))).abs().max()}")
```

```text
largest difference from one run: 0.0
```

## Resume in a query

Use a lazy Polars query when continuation rows live in Parquet files or streams too large for memory.

1. **Pass `load_state=` to `.rheon.fit_predict`,** as `later.rheon.fit_predict(load_state=...)`. Specs load automatically from the state file; pass `specs` as well if you want the query to validate them upfront.
2. **Pass `save_state=`** to save the new state after the final row (it may reuse the `load_state` path).
3. **Execute the query** with `sink_parquet` (streaming to disk) or `collect`.

**Protect against downstream write failures by writing dated state files.** Stopping a query early or hitting an error inside the bank leaves `save_state` untouched. However, a downstream failure after the bank (such as a full disk in `sink_parquet`) can still write the state on Polars 1.x ([The one gap](../explanation/state-and-resuming.md#the-one-gap-a-failure-after-the-bank)). Overwriting one state path in place is safe only when downstream steps cannot fail. Otherwise write per-run files such as `bank-2024-01-03.state` (loading `bank-2024-01-02.state` on a rerun), or use the command line, which commits output before saving state.

This example fits `lf`, saves state, and resumes lazily over `later` (using `lf` and `later` from [Example data](../EXAMPLE-DATA.md)):

```python
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0)
lf.rheon.fit_predict([spec], save_state="bank.state").sink_parquet("fitted.parquet")   # initial pass
(later.rheon.fit_predict(load_state="bank.state", save_state="bank.state")              # load state and save after final row
      .sink_parquet("more.parquet"))                                                     # execute lazily to disk
print(f"rows fed in all: {rp.ModelBank.load('bank.state').rows_fed}")
```

```text
rows fed in all: 800
```

## Resume from the command line

Use the standalone `rheon` binary for scheduled jobs without Python ([docs/RUNNER.md](../RUNNER.md#flags-and-the-toml-keys-they-override)).

1. **Pass `--config`** pointing to the TOML config matching the saved specs.
2. **Pass `--load-state`** naming the saved state file (spec mismatches are refused upfront).
3. **Pass `--input`** naming the new input file to override the TOML config's `input`.
4. **Pass `--output`** naming a fresh output file so the previous output is not overwritten.
5. **Pass `--save-state`** to persist the new state (reusing the loaded path is safe because the command line writes state only after committing output).

Fit `ticks.parquet` into `run.state`, then resume on `today.parquet`:

```sh
rheon --config job.toml --save-state run.state
rheon --config job.toml --load-state run.state --input today.parquet --output today-fitted.parquet --save-state run.state
```

```text
wrote 400 rows (1 chunk) to fitted.parquet
saved state to run.state
wrote 400 rows (1 chunk) to today-fitted.parquet
saved state to run.state
```

## Resume on input that overlaps the state

**Filter overlapping input through `bank.skip_learned` before feeding it to the bank.** A rerun or overlapping file starts at or before a group's last learned clock. By default the bank refuses that backward step ([chunk](../GLOSSARY.md#the-model-bank-and-what-it-reads) rejected untouched); if `restart_after_step_back` triggers, the model resets and re-learns the overlap from scratch. `skip_learned` drops already-learned rows lazily so every row is learned once:

| input row | `skip_learned` action |
|---|---|
| strictly before its group's last clock in any clocked spec, in a group already closed under `group_close="monotone"`, or strictly before the newest clock a spec under `group_close=["idle"]` has read, whatever its group | dropped (already past it) |
| otherwise, strictly after its group's last clock in at least one spec | kept (unlearned by that spec) |
| otherwise, belonging to a group a spec has never seen | kept |
| otherwise, with a null clock | kept so `fit_predict` refuses it with the row number |
| otherwise, with weight `0` at a last clock where no spec learned it at positive weight | kept (zero-weight rows neither learn nor advance clocks) |
| otherwise, tied at its group's last clock in every spec | dropped (already learned) |

**Pass `clock_runs_on=True` only when each group's clock increases monotonically across sessions and resets.** Because `skip_learned` compares against each group's last clock value, it cannot work when a clock starts over lower (such as a session clock resetting each morning). When any clocked spec sets `session` or `restart_after_step_back`, `skip_learned` raises `ValueError` unless you pass `clock_runs_on=True` to confirm the clock never steps back (for example, a wall-clock `Datetime` paired with a daily `session` column). If your clock genuinely resets each session, filter out learned rows yourself with Polars' `filter` on a globally increasing column such as a date or sequence ID.

**Banks whose specs all count rows without a `clock` raise `ValueError` in `skip_learned`.** If the rerun begins at the same starting row, slice past learned rows with `frame.slice(bank.rows_fed)`. Otherwise store a monotonic row index in the input and filter with Polars before the bank, or add a clock column to your specs.

1. **Load the saved state** with `rp.ModelBank.load(path)`.
2. **Filter the input with `bank.skip_learned(frame_or_query)`.** A lazy query stays lazy and preserves row order.
3. **Feed the remaining rows to the bank** — either directly or inside `.rheon.fit_predict(load_state=..., save_state=...)` as in [Resume in a query](#resume-in-a-query).

Temporal clocks compare exact instants in nanoseconds regardless of unit or time zone. If the continuation frame uses a coarser unit than the saved state (for example microseconds against nanosecond state), any row one step below a sub-microsecond last clock counts as earlier and is dropped. Because positive-weight rows at a group's last clock are dropped, avoid saving between two rows that share an identical clock value. When specs use different `group` columns, any row kept for one spec goes to every spec, so another spec that already saw it will learn that boundary row again.

This example saves a bank after 1,500 rows, shows the raw overlap refusal, filters with `skip_learned`, and verifies byte-for-byte state parity with one uninterrupted pass:

```python
import numpy as np

# Build a 2,000-row stream and write a rerun file starting 100 rows before the save point.
rng = np.random.default_rng(3)
x0, x1, noise = rng.standard_normal((3, 2_000))
stream = pl.DataFrame({"t": np.arange(2_000.0), "x0": x0, "x1": x1,
                       "y": 0.5 + 1.5 * x0 - 2.0 * x1 + 0.1 * noise})
stream.slice(1_400).write_parquet("rerun.parquet")        # overlaps rows 1,400 to 1,499
# Fit the first 1,500 rows and save state.
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0)
saved = rp.ModelBank([spec])
saved.fit_predict(stream.head(1_500))
saved.save("ridge.state")

# Feeding the raw overlap is refused without mutating the loaded bank.
bank = rp.ModelBank.load("ridge.state")                    # load saved state
try:
    bank.fit_predict(pl.read_parquet("rerun.parquet"))
except ValueError as e:
    print(str(e).split(". ")[0])                           # first sentence of the step-back error
kept = bank.skip_learned(pl.scan_parquet("rerun.parquet"))   # lazily drop the 100 overlapping rows
print(f"skip_learned keeps {kept.collect().height} of {pl.scan_parquet('rerun.parquet').collect().height} rows")

# Resume on kept rows and verify byte-for-byte state equality with an uninterrupted run.
(kept.rheon.fit_predict(load_state="ridge.state", save_state="ridge.state")
     .sink_parquet("rerun-fitted.parquet"))
one_run = rp.ModelBank([spec])
one_run.fit_predict(stream)
print(f"the state is one run's, byte for byte: {rp.ModelBank.load('ridge.state').save_bytes() == one_run.save_bytes()}")
```

```text
spec "ridge": clock column "t" steps back by 99 at row 0 (counting from 0), and restart_after_step_back is not set, so the bank refused the chunk and learned none of it
skip_learned keeps 500 of 600 rows
the state is one run's, byte for byte: True
```

**On the command line, pass `--skip-learned` alongside `--load-state`** (TOML key `skip_learned`), adding `--clock-runs-on` (TOML key `clock_runs_on`) wherever `skip_learned` requires `clock_runs_on=True`. Here the second command re-reads `ticks.parquet`, drops all 400 already-learned rows, and writes an empty output file:

```sh
rheon --config job.toml --save-state run.state
rheon --config job.toml --load-state run.state --skip-learned --output rerun-fitted.parquet --save-state run.state
```

```text
wrote 400 rows (1 chunk) to fitted.parquet
saved state to run.state
wrote 0 rows (0 chunks) to rerun-fitted.parquet
saved state to run.state
```

## Key parameters

Control state loading, spec validation, memory caps, and overlap filtering with these core resume parameters:

| parameter | default | effect |
|---|---|---|
| `load_state` (on `.rheon.fit_predict`) | `None` | Path to a saved state file loaded before processing continuation rows. |
| `save_state` (on `.rheon.fit_predict`) | `None` | Destination path where updated bank state is written after the final row. |
| `specs` (on `ModelBank.load` / `fit_predict`) | `None` | Optional spec list validated against the saved state's specs before any row runs. |
| `max_total_bytes` (on `ModelBank.load`) | `None` | Re-applies a bank-wide byte cap on resume, because run-level byte caps are not saved inside state files. |
| `clock_runs_on` (on `bank.skip_learned`) | `False` | Set `True` to confirm clocks increase monotonically across `session` or `restart_after_step_back` boundaries. |

## Check that it worked

Resuming from a state saved by the same rheon version matches an uninterrupted pass bit for bit on the same OS, and within `1e-12 × (1 + |value|)` across operating systems. States saved by any earlier release from 1.0 onward also load and continue bit for bit unless the [CHANGELOG](../../CHANGELOG.md) documents a tolerance or behavioral change for that model ([docs/STATE-WORKFLOW.md](../STATE-WORKFLOW.md)).

**Verify parity against one uninterrupted run over the combined stream.** Compare continuation `pred_<target>` values (as in [Resume a bank object](#resume-a-bank-object)) or compare `save_bytes()` directly (as in [Resume on input that overlaps the state](#resume-on-input-that-overlaps-the-state)). Remember that without `coef_every` or `max_rows_between_coefs`, `coef` is emitted on each group's last non-[skipped](../GLOSSARY.md#the-model-bank-and-what-it-reads) row per chunk, so chunk boundaries can shift which rows carry `coef`.

**Diagnose load errors from the error returned by `rp.ModelBank.load`:**

| what you see | what it means | what to do |
|---|---|---|
| `FileNotFoundError` | state file does not exist at the path | build a new bank with `rp.ModelBank(specs)` on a first run, or fix the path |
| `ValueError` reporting spec mismatch or non-state file | file is not a bank state, or saved specs mismatch `specs=` | check the path or pass the exact specs used to save the state |
| `ValueError` naming `max_held_rows` or `max_state_bytes` | state holds more delayed rows or bytes than the caller's cap | increase `max_held_rows` or `max_state_bytes` to at least the count or bytes reported in the error |
| `ValueError` reporting contradictory internal state | saved internal state contradicts its own spec | refit the bank from raw input |
| `ValueError` reporting a damaged file | file was truncated or corrupted (checksum mismatch) | load an intact backup or refit from raw input |
| `ValueError` reporting a newer schema or envelope version | state was saved under a newer rheon version | upgrade rheon to the saving version or newer |
| `ValueError` reporting an older version (`0.13.0` or earlier) | state uses a pre-1.0 schema | refit from raw input; inspect your build's schema with `rheon.schema_version()` |

This check demonstrates three failed loads — missing file, mismatched spec, and non-state file (using `df` and `ticks.parquet` from [Example data](../EXAMPLE-DATA.md)):

```python
# Save a valid bank, then define a mismatched spec.
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0)
bank = rp.ModelBank([spec])
bank.fit_predict(df)
bank.save("bank.state")
other = rp.spec.ewridge("ridge", targets=["y"], features=["x0"], clock="t", half_life=600.0, gap_cap=300.0)
# Trigger three distinct load errors: missing file, spec mismatch, and invalid file format.
for path, specs in [("nowhere.state", [spec]), ("bank.state", [other]), ("ticks.parquet", None)]:
    try:
        rp.ModelBank.load(path, specs=specs)
    except (FileNotFoundError, ValueError) as e:
        print(f"{type(e).__name__}: {e}")
```

```text
FileNotFoundError: [Errno 2] No such file or directory: 'nowhere.state'
ValueError: state file: its specs do not match the bank's specs: spec "ridge" (1 of 1) differs at features: ["x0","x1"] in the file, ["x0"] in the bank. Load the state with the specs it was saved with.
ValueError: state file: these bytes are not a rheon bank state file, or the file is cut short. Load a whole file that ModelBank.save or the command line's save_state wrote.
```

To score live feature-only rows from a saved state without learning or updating state, switch to `.rheon.predict` in [Serve from a saved state](serve-from-a-saved-state.md). To save and resume a multi-stage pipeline combining `with_windows` or `bars` with a model bank atomically, use [Checkpoint a pipeline of stages](checkpoint-a-pipeline-of-stages.md).

## Next steps

Extend this workflow with related guides and references:

- [Save a state](save-a-state.md) — write bank state from Python, lazy queries, or the command line.
- [Serve from a saved state](serve-from-a-saved-state.md) — predict new feature-only rows without mutating saved state.
- [Checkpoint a pipeline of stages](checkpoint-a-pipeline-of-stages.md) — checkpoint windows, bars, and model banks together in one manifest.
- [State and resuming](../explanation/state-and-resuming.md) — format guarantees, failure boundaries, and cross-platform reproducibility.
