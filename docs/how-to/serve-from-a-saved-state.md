<!-- kind: how-to -->
# Serve from a saved state

Generate predictions from a saved [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) [state](../GLOSSARY.md#saving-and-serving) without modifying the models — from Python frames, lazy Polars queries, or the command line.

To [serve](../GLOSSARY.md#saving-and-serving) is to predict every new row against a frozen state. Because `predict` never learns or moves state, it runs concurrently across any number of threads and faster than learning. On a 1M-row frame measured on 2026-09-29, `ewridge` served `1.85×` faster than `fit_predict` at 5 features and `2.8×` faster at 20 features. To keep learning from new rows instead, see [Resume from a saved state](resume-from-a-saved-state.md). For how saved states preserve everything needed to serve or resume, see [A bank's state and resuming it](../explanation/state-and-resuming.md).

## Prerequisites

Prepare your saved state file and the rows to predict:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The Python examples use `df` (400 initial rows), `today` (the next 400 rows on clock `t`), and `later` (a lazy [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) over `today.parquet`).
- A [saved state](../GLOSSARY.md#saving-and-serving) created by `bank.save`, a query's `save_state=`, or the command line's `--save-state`.
- Input rows containing every feature, clock, group, and session column named by the state's [specs](../GLOSSARY.md#the-model-bank-and-what-it-reads) (target columns may be omitted). Serve only rows the state has not already learned, or predictions will reflect their own targets ([What predicting before learning cannot guarantee](../explanation/out-of-sample.md#what-predicting-before-learning-cannot-guarantee)).
- For command-line serving: the `rheon` binary, [built from the source](../RUNNER.md#building-it-from-source), `job.toml` from [Run a bank over a file](run-a-bank-from-the-command-line.md#run-a-bank-over-a-file), and `run.state` from [Save the state for the next run](run-a-bank-from-the-command-line.md#save-the-state-for-the-next-run).

## Serve in Python

Use `ModelBank.predict` for in-memory frames and `.rheon.predict` for lazy Parquet queries or larger-than-memory streams.

To serve an in-memory frame:

1. **Load the bank with `rp.ModelBank.load(path)`.** Pass `specs=[...]` if you want to validate that the file matches your expected specs.
2. **Call `bank.predict(frame)`.** It returns `frame` with one output column appended per spec while leaving the bank untouched.

To serve a lazy Polars query:

1. **Chain `.rheon.predict(loaded_or_path)` onto the query.** Passing a `ModelBank` reads its state when the query executes. Passing a file path reads the file once when the query is built, so rebuild the query to pick up a newer state file.
2. **Execute the query** with `collect()` or `sink_parquet` (streaming directly to disk).

This example fits `df`, saves `bank.state`, and serves `today` / `later` all three ways, verifying constant `weight_sum` and identical outputs (using `df`, `today`, and `later` from [Example data](../EXAMPLE-DATA.md)):

```python
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0)
bank = rp.ModelBank([spec])
bank.fit_predict(df)
bank.save("bank.state")

# Load with spec validation.
loaded = rp.ModelBank.load("bank.state", specs=[spec])
# Serve three ways: eager frame, query referencing the loaded bank, and query referencing the file path.
served = loaded.predict(today)                             # frozen state; bank does not mutate
in_query = later.rheon.predict(loaded).collect()          # reads bank state when query executes
from_file = later.rheon.predict("bank.state").collect()   # reads file once when query is built
# Confirm weight_sum never moves and all three modes match exactly.
weights = served["ridge"].struct.field("weight_sum")
print(f"weight_sum on every row: {weights.min():.4f} to {weights.max():.4f}; the three agree: "
      f"{served['ridge'].equals(in_query['ridge']) and in_query['ridge'].equals(from_file['ridge'])}")
```

```text
weight_sum on every row: 320.4975 to 320.4975; the three agree: True
```

## Serve from the command line

Use `rheon --predict` for scheduled serving without Python ([docs/RUNNER.md](../RUNNER.md#flags-and-the-toml-keys-they-override)).

1. **Pass `--config`** naming the TOML config matching the saved specs.
2. **Pass `--load-state`** naming the saved state file (spec mismatches are refused).
3. **Pass `--predict`** to predict without learning. Any `save_state` or `closed_groups` key in the TOML file is ignored so one config fits and serves. Passing `--save-state` or `--closed-groups` explicitly beside `--predict` is refused.
4. **Pass `--input`** naming the new rows to predict.
5. **Pass `--output`** naming a fresh destination file.

Serve `today.parquet` using `run.state` (fitted earlier on `ticks.parquet`):

```sh
rheon --config job.toml --load-state run.state --predict --input today.parquet --output today-served.parquet
```

```text
wrote 400 rows (1 chunk) to today-served.parquet
```

## How each kind of row is served

Every row is evaluated against the frozen state, with specific rules for edge cases:

| row condition | `predict` behavior |
|---|---|
| target column absent | accepted; `resid_<target>` is null |
| weight column present | ignored (not read) |
| unseen group key | emits null predictions |
| null or unusable feature value | emits null predictions (same skip rule as `fit_predict`) |
| clock earlier than the group's last learned clock | predicted against the frozen state with zero elapsed clock step (never refused, never resets) |
| session boundary where `session_gap="reset"` or `group_close="session"` would reset the group | emits null predictions with `weight_sum` equal to `0` |
| rows arriving while earlier rows remain buffered under `embargo` | predicted against the frozen state without releasing buffered rows; `weight_sum` and `learned_clock` remain fixed until a future `fit_predict` releases them |

## Key parameters

Control state validation, streaming chunk size, and concurrency when serving in Python or from the command line with these main parameters:

| parameter | default | effect |
|---|---|---|
| `specs` (on `ModelBank.load`) | `None` | Verifies that the loaded file matches your expected specs; `None` accepts the embedded specs unchecked. |
| `bank` (on `.rheon.predict`) | required | Accepts either a loaded `ModelBank` (read at execution time) or a state path (read once when the query is built). |
| `chunk_size` (on `.rheon.predict`) | `None` (`100,000`) | Rows predicted per streaming chunk without altering outputs. |
| `threads` (on `ModelBank.load` / `.rheon.predict`) | `None` (shared pool) | Controls concurrent serving threads; predictions stay identical across every thread count. |
| `--predict` (command line) | off | Runs `rheon` read-only against `--load-state`, ignoring `save_state` and `closed_groups` in the TOML file. |

## Check that it worked

**Row *i* of `predict` matches what `fit_predict` would output if row *i* arrived next on its group's stream.** Every field matches `fit_predict`'s schema — `pred_<target>`, `weight_sum`, `sigma_<target>`, `zscore_<target>`, `emit_selected` winners, and metrics ([docs/DIAGNOSTICS.md](../DIAGNOSTICS.md); [OUTPUTS.md](../OUTPUTS.md)). Two frozen-state differences apply: `emit_drift` never triggers, and `coef` appears only on each group's last non-[skipped](../GLOSSARY.md#the-model-bank-and-what-it-reads) row per chunk because coefficients never change. Repeated `predict` calls produce identical numbers on any thread count.

**Verify the first served row against one uninterrupted run over the initial and new rows combined.** Only row 0 of `today` sees the exact same state in both runs; later rows diverge because `fit_predict` learns from each preceding row of `today`. This check uses `df` and `today` from [Example data](../EXAMPLE-DATA.md), plus `served` from [Serve in Python](#serve-in-python):

```python
one_run = rp.ModelBank([spec]).fit_predict(pl.concat([df, today]))   # uninterrupted reference
first = served["ridge"].struct.field("pred_y")[0]
print(f"today's first row, served: {first:.6f}; one run: {one_run['ridge'].struct.field('pred_y')[400]:.6f}")
```

```text
today's first row, served: 1.603543; one run: 1.603543
```

| what you see | what it means | what to do |
|---|---|---|
| predictions are null for a group | the group key was unseen when the state was saved, or a feature was unusable | check `bank.groups()` to confirm the group exists in the state and verify feature nulls |
| `resid_<target>` is null on every row | the input frame omitted the target column | expected for live serving; include the target column if you want residuals computed |
| query passed a file path ignores a refreshed `.state` file | `.rheon.predict("bank.state")` loads the file once when the query is built | rebuild the query or pass a live reloaded `ModelBank` object |
| command line refuses `--save-state` or `--closed-groups` | explicit write flags conflict with `--predict` read-only mode | remove those flags from the command (keys inside `job.toml` are ignored safely) |

When incoming rows carry targets and should keep updating model state instead of staying frozen, switch to [Resume from a saved state](resume-from-a-saved-state.md).

## Next steps

Extend this workflow with related guides and references:

- [Resume from a saved state](resume-from-a-saved-state.md) — continue learning from a saved state across sequential files or overlapping inputs.
- [Save a state](save-a-state.md) — write atomic binary state files from Python, queries, or the command line.
- [Run a bank from the command line](run-a-bank-from-the-command-line.md) — configure `job.toml` and schedule unattended batch runs.
- [A bank's state and resuming it](../explanation/state-and-resuming.md) — how frozen states preserve exact coefficients, clocks, and warm-up metadata.
