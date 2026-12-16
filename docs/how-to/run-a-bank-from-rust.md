<!-- kind: how-to -->
# Run a bank from Rust

Embed a rheon model bank directly in a Rust service with the `rheon-bank` crate — no Python runtime required. It executes the same Rust engine as the Python package on plain Rust slices, fits or serves Python-saved states byte for byte, computes the same window and Fourier features as Python, and recovers cleanly from refused chunks.

## Prerequisites

Prepare your Rust project and, when serving models fitted in Python, your exported specs and state:

- A Rust compiler meeting the workspace's `rust-version`, and a Cargo project.
- For the Python hand-off, rheon installed with Polars.
- Spec JSON written by `rp.spec.to_json` and a [state file](../GLOSSARY.md#saving-and-serving) saved by `ModelBank.save`. Python and Rust read and write each other's state files byte for byte.

## Add the crate

`rheon-bank` is not published on crates.io. Depend on it from the GitHub repository at a release tag (or via `path` from a local checkout):

```toml
[dependencies]
rheon-bank = { git = "https://github.com/rheon-dev/rheon", tag = "<release tag>" }
```

Cargo builds `rheon-bank` as a normal Rust library and links its pinned Polars core internally. Because the plain-column API exposes no Polars or Arrow types, your crate can use a different Polars version — or none at all — without conflict. Run `cargo doc -p rheon-bank --open` in a checkout to inspect every method, including `set_threads`, `set_max_total_bytes`, `total_bytes`, `groups`, `drop_groups`, and `take_notices`.

## Fit and serve a bank in Rust

Feed the bank a `Batch` of named columns and read back one `Output` per spec, each holding named `Field` vectors matching Python's output fields. Every prediction uses only rows learned prior to it.

1. **Parse specs with `Spec::from_json` or `Spec::list_from_json`** and construct the bank with `Bank::new`.
2. **Build a `Batch` of `Column` slices** using `Column::f64`, `Column::str`, integer, `bool`, or temporal constructors.
3. **Call `fit_predict`, `fit`, or `predict`.** `fit_predict` predicts each row then learns it, `fit` learns without returning outputs, and `predict` serves rows without learning or requiring target columns.
4. **Extract output values with `out[i].field("pred_y")` and `f64_at(row)`,** which returns `None` when a row is withheld or null.
5. **Persist and reload state with `save` / `save_bytes` and `Bank::load` / `Bank::load_bytes`.**

This example (verified by `cargo test -p rheon-bank --doc`) fits `y = 1 + 2x` on 20 rows, reloads from saved bytes, verifies identical continuation, and predicts a new row:

```rust
use rheon_bank::{Bank, Batch, Column, Spec};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Parse a spec from JSON (omitting `clock` counts rows, so `half_life` is in rows).
    let spec = Spec::from_json(r#"{
        "name": "ridge",
        "model": {"type": "ewridge", "ridge": 1e-6},
        "targets": ["y"],
        "features": ["x"],
        "half_life": 20.0,
        "min_weight": 3.0
    }"#)?;
    let mut bank = Bank::new(vec![spec])?;

    // 2. Build input columns for the first 20 rows.
    let x: Vec<f64> = (0..40).map(|i| (i % 5) as f64).collect();
    let y: Vec<f64> = x.iter().map(|x| 1.0 + 2.0 * x).collect();
    let first = Batch::new(&[Column::f64("x", &x[..20]), Column::f64("y", &y[..20])])?;

    // 3 and 4. Predict and learn; `pred_y` is None until `min_weight` rows are learned.
    let out = bank.fit_predict(&first)?;
    let pred = out[0].field("pred_y").unwrap();
    assert_eq!(pred.f64_at(0), None);
    assert!((pred.f64_at(19).unwrap() - 9.0).abs() < 1e-4, "x = 4, so y = 9");

    // 5. Save and reload state; continuation matches the original bank bit for bit.
    let bytes = bank.save_bytes()?;
    let mut resumed = Bank::load_bytes(&bytes, None)?;
    let rest = Batch::new(&[Column::f64("x", &x[20..]), Column::f64("y", &y[20..])])?;
    assert_eq!(bank.fit_predict(&rest)?, resumed.fit_predict(&rest)?);

    // 3. Score a single row without learning (no target column required).
    let score = Batch::new(&[Column::f64("x", &[2.0])])?;
    let pred = resumed.predict(&score)?;
    assert!((pred[0].field("pred_y").unwrap().f64_at(0).unwrap() - 5.0).abs() < 1e-4);
    Ok(())
}
```

## Serve a bank fitted in Python

Because every state file embeds its specs, a bank fitted in Python loads in Rust with a single call. Match the exact column types used during Python fitting: keep an integer clock at its original width and a `Datetime` clock in its original unit and time zone.

1. **Fit and save the bank in Python** with `bank.save(path)`.
2. **Load it in Rust with `Bank::load(path, None)`.** Pass `Some(specs.as_slice())` instead of `None` to reject any state whose specs differ.
3. **Predict new rows with `predict`** or continue learning with `fit_predict`.

Fit `y = 1 + 2x` in Python and print its reference prediction at `x = 2`:

```python
import polars as pl
from rheon import polars as rp

# Generate 40 rows of y = 1 + 2x and write to Parquet.
x = [float(i % 5) for i in range(40)]
pl.DataFrame({"x": x, "y": [1.0 + 2.0 * v for v in x]}).write_parquet("line.parquet")

# Fit the bank lazily and save state for Rust.
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x"], half_life=20.0, min_weight=3.0)
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("line.parquet"))
bank.save("ridge.state")

# Print Python's prediction at x = 2 to compare against Rust.
print(f"{bank.predict(pl.DataFrame({'x': [2.0]}))['ridge'].struct.field('pred_y')[0]:.6f}")
```

```text
5.000000
```

Load `ridge.state` in Rust and predict `x = 2.0`:

```rust
use std::path::Path;

use rheon_bank::{Bank, Batch, Column};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bank = Bank::load(Path::new("ridge.state"), None)?;
    let row = Batch::new(&[Column::f64("x", &[2.0])])?;
    let out = bank.predict(&row)?;                          // score without learning; no target needed
    println!("{:?}", out[0].field("pred_y").and_then(|f| f.f64_at(0)));
    Ok(())
}
```

Rust and Python produce identical predictions to the bit and byte-for-byte identical state files.

## Make window and Fourier features in Rust

A bank fitted in Python on columns from `rp.stream.with_windows` and `rp.ops.fourier` needs the same columns in Rust. The crate runs both and matches Python's numbers to the bit.

1. **Write the window run's configuration as JSON.** Include a list of formulas — each a name and a compact tree such as `["ewm_mean", ["col", "x"], {"half_life": "10m"}]` — alongside the clock settings `with_windows` takes, such as `"clock": "t"` and `"gap_cap": "1h"`. That tree matches the format of a spec's formula target across releases.
2. **Build the run with `Windows::new(config, &batch)`** and feed each `Batch` chunk to `feed`, which returns resolved rows with one column per formula. Any row with a look-ahead formula returns in a later chunk once its look-ahead window resolves.
3. **Add Fourier terms with `ops::fourier` or `ops::calendar_fourier`.** Both return the `Batch` with the added columns under the same names Python produces.
4. **Feed the result to the bank.** Read any column with `batch.field(name)`.
5. **Call `finish` at stream end**, or call `settle` followed by `save_bytes` to pause and resume later. `Windows::load_bytes` resumes from those bytes just like `with_windows(load_state=...)`.

## Recover from a refused batch

Most refusals — such as a backward clock step — return an `Error` with a descriptive `kind()` before modifying any model, leaving the bank intact. However, a refusal encountered partway through learning (such as exceeding a window budget under `drift_action = "reset"`), or a panic after learning begins, leaves the bank broken.

1. **Inspect `bank.is_broken()` whenever a call returns `Err`.**
2. **If `is_broken()` is `false`,** fix the input `Batch` and submit it again.
3. **If `is_broken()` is `true`,** reload the last saved state or construct a new bank. A broken bank refuses every further `fit`, `predict`, `fit_predict`, `save`, `save_bytes`, and `drop_groups` call with `ErrorKind::Refused`.

## Key parameters

Control spec loading, execution modes, resource caps, group pruning, and recovery in `rheon-bank` with these methods:

| option | when to set it | effect |
|---|---|---|
| `Spec::from_json` / `Spec::list_from_json` | building a bank in Rust | Parses spec JSON exported by `rp.spec.to_json` (or written directly) into validated `Spec` values for `Bank::new`. |
| `Bank::load(path, expected)` / `load_bytes` | resuming or serving saved state | Loads specs and group state byte for byte from Python or Rust; pass `Some(&specs)` to reject mismatched specs. |
| `fit_predict` / `fit` / `predict` | processing each `Batch` | Predict-then-learn (`fit_predict`), learn-only (`fit`), or frozen serving without targets (`predict`). |
| `set_threads` / `set_max_total_bytes` | tuning throughput and RAM | Caps the bank's thread pool (`Option<usize>`) and total state bytes across all groups (`Option<f64>`). |
| `groups` / `drop_groups` / `drop_groups_before` / `take_notices` | operating long-lived services | Lists active group keys, evicts groups to reclaim memory (by key, or every group whose last clock is before a `Clock`), and drains pending readiness warnings. |
| `is_broken()` & `checkpoint::{save, load}` | handling refusals or multi-stage runs | Checks whether a failed chunk left the bank unusable, or exchanges multi-stage checkpoints with `rp.stream.save_checkpoint`. |

## Check the result

**Predict identical rows in Python and Rust from the same saved state and verify that their outputs match**, as shown for `x = 2`.

| what you see | what it means | what to do |
|---|---|---|
| `ErrorKind::ColumnNotFound` | `Batch` omits a column required by a spec (message lists present columns) | add the missing column with the exact spec name |
| `ErrorKind::WrongType` | column dtype does not match its role, such as text for a feature | pass the same column type used during Python fitting |
| `ErrorKind::State` | file is not a bank state, was saved by a newer release, or mismatches `expected` specs | load a compatible state file or pass matching expected specs |
| `ErrorKind::Refused` | bank refused a row (for example, a backward clock step) or is already broken | fix the chunk; if `is_broken()` is `true`, reload the last saved state |
| `pred_y` is `None` | row is withheld, such as before reaching `min_weight` | inspect the `withheld_reason` output field |
| two Polars versions in Cargo's build | your binary depends on a different Polars version than `rheon-bank` pins | no action needed; Cargo isolates both crates and plain columns pass no Polars types |

For zero-Python file-to-file runs over Parquet files without writing Rust, use the `rheon` binary in [Run a bank from the command line](run-a-bank-from-the-command-line.md). If your Rust service already holds zero-copy Arrow arrays, use `rheon_bank::arrow` (`cargo doc -p rheon-bank --open`).

## Next steps

Extend this workflow with these related guides and references:

- [Save a state](save-a-state.md) — persist Python bank states and raw bytes that `Bank::load` reads byte for byte.
- [Checkpoint a pipeline of stages](checkpoint-a-pipeline-of-stages.md) — exchange multi-stage window and bank checkpoints between Python and Rust.
- [Run a bank from the command line](run-a-bank-from-the-command-line.md) — run standalone Parquet jobs using TOML specs without writing Rust.
- [Read a state without this library](read-a-state-without-this-library.md) — export bank state as standard JSON for inspection in any language.
