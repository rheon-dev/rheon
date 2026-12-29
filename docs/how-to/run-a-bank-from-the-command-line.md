<!-- kind: how-to -->
# Run a bank from the command line

Run a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) from file to file with the standalone `rheon` binary — ideal for scheduled jobs or deployments without Python.

The [command line](../GLOSSARY.md#saving-and-serving) program reads a TOML config, executes the same specs as Python, shares the same binary state files, and produces identical predictions to the bit. Command-line flags override most TOML settings. For the full reference of flags, TOML keys, and exit codes, see [docs/RUNNER.md](../RUNNER.md).

## Prerequisites

Prepare the binary, input file, and working directory before creating the TOML config:

- The standalone `rheon` binary, [built from the source](../RUNNER.md#building-it-from-source) of the same version as the Python package, if you use both.
- [Example data](../EXAMPLE-DATA.md) built in the directory where you run the commands. These examples read `ticks.parquet`, 400 rows ordered by clock `t`.
- An input file in Parquet, Arrow IPC (`ipc` or `ipc_stream`), CSV, or NDJSON containing every column your specs read, including targets. You can also pipe an Arrow IPC stream on standard input with `--input - --input-format ipc_stream`, and write to standard output with `--output - --output-format ipc_stream`.

## Run a bank over a file

Define the job once in TOML, validate it with `--dry-run`, and execute it on any schedule.

1. **Materialize any row-level derived targets in the input file.** Compute expressions such as returns relative to a mid-price with Polars' `with_columns` before writing the file. A [formula target](../GLOSSARY.md#fitting-a-model) (a window expression in TOML) must look ahead, just as in Python ([Specs in TOML](../RUNNER.md#specs-in-toml)).
2. **Write the TOML config** with `input`, `output`, and one `[[specs]]` table per [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads). Shared spec parameters go in `[[specs]]`, and model-specific settings go in `[specs.model]`. Save this file as `job.toml` alongside `ticks.parquet`:

   ```toml
   input = "ticks.parquet"      # streamed in chunks; extension selects format
   output = "fitted.parquet"    # input columns plus one output column per spec

   [[specs]]                    # one entry per spec
   name = "ridge"               # output column name
   targets = ["y"]              # or a formula target table; see Specs in TOML
   features = ["x0"]
   clock = "t"                  # clock column used for half_life and gap_cap
   half_life = 500.0            # decay half-life in units of t
   gap_cap = 300.0              # maximum decay step across clock gaps
   min_weight = 5.0             # withhold predictions below this weight_sum
   [specs.model]
   type = "ewridge"
   ```

   Relative paths inside the TOML file resolve from the TOML file's directory, while flag paths resolve from the current working directory ([Input and output files](../RUNNER.md#input-and-output-files)). A TOML config therefore runs identically from any scheduler directory. See [examples/bank.toml](../../examples/bank.toml) for a fuller config and [Specs in TOML](../RUNNER.md#specs-in-toml) for all supported keys.

3. **Validate the config with `--dry-run`.** It checks the schema and prints every `<spec>.<field>` output name without reading any data rows.
4. **Run the job with `--config`.** Value-level checks (such as backward clock steps) run as chunks stream through. When standard error is a terminal, `rheon` draws an in-place progress line above the summary. Logs and pipes omit it automatically, and `--quiet` suppresses it everywhere.

Validate `job.toml` first, then run it:

```sh
rheon --config job.toml --dry-run
rheon --config job.toml
```

```text
config OK: 1 spec(s)
  ridge (ewridge):
    ridge.pred_y
    ridge.resid_y
    ridge.weight_sum
    ridge.settled_frac
    ridge.withheld_reason
    ridge.coef
    ridge.support_coef
input:  ticks.parquet (parquet)
output: fitted.parquet (parquet)
chunk_size: 100000
wrote 400 rows (1 chunk) to fitted.parquet
```

**`--dry-run` catches setup errors before any data is processed.** It reads the input schema (from a Parquet footer or a CSV's leading rows), loads `--load-state` if set, and runs the bank on zero rows. It catches missing or mismatched state files, missing spec columns (including columns dropped by `keep_columns`), and embargoes shorter than a formula target's window. It also catches output-column collisions (such as an input column named `ridge.pred_y` in CSV) and unwritable output, state, or closed-groups directories.

## Save the state for the next run

**Pass `--save-state` to persist the bank's [state](../GLOSSARY.md#saving-and-serving) after the output file commits.** Because the command line saves state last, a failed run leaves both the previous output and the state untouched. The file matches `ModelBank.save` and `lf.rheon.fit_predict`'s `load_state` / `save_state` byte for byte ([One state file, however the bank is run](../explanation/state-and-resuming.md#one-state-file-however-the-bank-is-run)).

1. **Set `--save-state` on the command line** (or `save_state` in `job.toml`).
2. **Pass `--load-state` on the next run to keep learning.** See [Resume from the command line](resume-from-a-saved-state.md#resume-from-the-command-line), including `--skip-learned` and `--clock-runs-on` for overlapping inputs.
3. **Pass `--predict` alongside `--load-state` to serve without learning.** See [Serve from the command line](serve-from-a-saved-state.md#serve-from-the-command-line).

Fit `job.toml` over `ticks.parquet` and save the final state to `run.state`:

```sh
rheon --config job.toml --save-state run.state
```

```text
wrote 400 rows (1 chunk) to fitted.parquet
saved state to run.state
```

## Keep only the state

**Pass `--no-output` when you want only the saved state or closed groups, with no per-row output file.** Every run still needs at least one destination (`output`, `save_state`, or `closed_groups`, as described in [Closed groups to a sidecar file](../RUNNER.md#closed-groups-to-a-sidecar-file)), or `rheon` refuses it before reading a row. Because `--no-output` emits no predictions, it behaves like `ModelBank.fit` and accepts any embargo alongside a formula target.

```sh
rheon --config job.toml --no-output --save-state gram.state
```

```text
processed 400 rows (1 chunk), no output
saved state to gram.state
```

## Stream over standard input and standard output

**Pass `--input - --input-format ipc_stream` and `--output - --output-format ipc_stream` to pipe an Arrow IPC stream through `rheon` with no files on disk.** Each incoming Arrow IPC chunk is learned and flushed to standard output immediately, so memory stays flat regardless of stream length. Under `--output -`, the summary moves to standard error, and `--quiet` omits it so standard output holds only Arrow IPC bytes.

```sh
rheon --config job.toml --input ticks.parquet --output - --output-format ipc_stream --output-layout flat > stream.arrows
rheon --config job.toml --input - --input-format ipc_stream --output piped.parquet < stream.arrows
```

```text
wrote 400 rows (1 chunk) to -
wrote 400 rows (1 chunk) to piped.parquet
```

The first command writes an Arrow IPC stream (`ipc_stream`) to standard output, sending its summary to standard error (`--output-layout flat` avoids a name clash with the downstream `ridge` struct). The second reads that stream back from standard input (`--input -`). Pass `--quiet` when a downstream consumer should receive no summary lines on standard error either. See [Stream from ClickHouse](stream-from-clickhouse.md) and [Stream from kdb+](stream-from-kdb.md) for database pipes.

## Key parameters

Control config validation, state files, serving mode, and streaming execution on the `rheon` command line with these six options:

| flag / TOML key | default | effect |
|---|---|---|
| `--config` | required | Path to the TOML config file; relative paths inside TOML resolve from the config file's directory. |
| `--dry-run` | off | Validates config, input schema, and loaded state on zero rows, then prints every `<spec>.<field>` output column. |
| `--load-state` / `--save-state` | unset | Resumes from an existing state file and commits final bank state after the primary output succeeds. |
| `--predict` (`predict`) | off | Predicts rows from `--load-state` without learning (refuses `--save-state` and `--closed-groups`). |
| `--no-output` | off | Skips per-row output when saving only `--save-state` or `--closed-groups`. |
| `--chunk-size`, `--threads`, `--output-layout` | `100,000`, all cores, `struct` | Tune streaming chunk size, worker thread count, and nested (`struct`) vs. flattened (`flat`) output columns. |

## Check that it worked

**Check the exit status first: `0` means success.** Exit code `1` indicates a refused config or runtime error, and `2` indicates invalid command-line arguments ([Exit status](../RUNNER.md#exit-status)). Error messages and [readiness warnings](../GLOSSARY.md#warm-up-and-readiness) both print to standard error, so non-empty standard error alone does not indicate failure.

**Inspect the summary on standard output.** Each run prints the rows and chunks written (`wrote ...`) and any saved path (`saved state to ...`). See [Run a bank over a file](#run-a-bank-over-a-file) and [Save the state for the next run](#save-the-state-for-the-next-run) for sample output. If any [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) ended unready, `rheon` prints one summary line per spec, such as `spec "ridge": 2 groups whose last row was withheld (below_min_weight 2)`. When ridge shrinkage dominates a coefficient, that line appends `; 3 groups with support_coef_min < 0.5`. Automation scripts should rely on exit codes and output files rather than parsing summary wording, which minor releases may adjust.

**Cross-check the TOML specs directly in Python with `tomllib`.** Each `[[specs]]` table deserializes into the exact dict format `rp.ModelBank` expects. This check reads `job.toml` from [Run a bank over a file](#run-a-bank-over-a-file) and confirms it matches `rheon.spec.ewridge`:

```python
import tomllib

from rheon import polars as rp

with open("job.toml", "rb") as f:                      # tomllib requires binary mode
    bank = rp.ModelBank(tomllib.load(f)["specs"])
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0"], clock="t",
                       half_life=500.0, gap_cap=300.0, min_weight=5.0)
print(f"the same spec: {bank.specs[0] == spec}")
```

```text
the same spec: True
```

Predictions written by `rheon` match the Python bank to the bit ([Specs in TOML](../RUNNER.md#specs-in-toml)).

| what you see | what it means | what to do |
|---|---|---|
| exit code `2` with a usage message | unknown flag or missing argument | run `rheon --help` and check flag spellings |
| exit code `1` during `--dry-run` | missing input column, output column collision, unreadable state, or short embargo | fix the column, path, or embargo named on standard error |
| refusal when passing `--no-output` | neither `--save-state` nor `--closed-groups` was set | provide at least one destination (`output`, `save_state`, or `closed_groups`) |
| non-empty standard error alongside exit code `0` | progress lines and readiness warnings write to standard error | rely on exit code `0` and pass `--quiet` to suppress interactive progress lines |
| relative paths resolve unexpectedly | TOML paths resolve from the TOML file's directory, while flag paths resolve from the working directory | keep job-relative paths inside TOML or pass explicit flag paths |

When a pipeline needs dynamic Polars feature transforms or window operators in the same pass, switch to [Run a bank in a query](run-a-bank-in-a-query.md). For live chunk-by-chunk inspection in Python, see [Run a bank in a Python loop](run-a-bank-in-a-python-loop.md).

## Next steps

Extend this workflow with related guides and references:

- [Resume from a saved state](resume-from-a-saved-state.md#resume-from-the-command-line) — continue learning across scheduled runs with `--load-state` and `--skip-learned`.
- [Serve from a saved state](serve-from-a-saved-state.md#serve-from-the-command-line) — serve live chunks without learning using `--predict`.
- [Run a bank in a query](run-a-bank-in-a-query.md) — build lazy Polars pipelines with `.rheon.fit_predict` when Python transforms are needed.
- [The `rheon` command line](../RUNNER.md) — full reference for every flag, TOML key, closed-groups sidecar, and exit status.
