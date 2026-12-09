<!-- kind: how-to -->
# Run a bank from Rust

This how-to is for anyone who wants to run a bank inside a Rust program,
such as a service that predicts rows as they arrive, with no Python. It
uses the `rheon-bank` crate, which runs the bank the Python package runs,
on plain Rust columns. It fits a bank in Rust, serves a bank fitted in
Python, makes the window and Fourier features the Python package makes,
and recovers from a refused batch.

## Prerequisites

These steps need a Rust program and, to serve a bank fitted in Python,
the library:

- A Rust compiler at least as new as the workspace's `rust-version`, and
  a Cargo project.
- For the Python part, rheon installed with Polars.
- The specs as JSON, which `rp.spec.to_json` writes, and the [state
  file](../GLOSSARY.md#saving-and-serving) that `ModelBank.save` writes.
  The crate reads both, and writes a state file Python reads.

## Add the crate

The crate is not on crates.io. A program depends on it from the
repository, at the tag of a release, or by `path` from a checkout:

```toml
[dependencies]
rheon-bank = { git = "https://github.com/rheon-dev/rheon", tag = "<release tag>" }
```

Cargo builds it as a Rust library and links it, with the Polars version it
pins, into the program. Its columns and outputs are plain Rust types, so a
program that uses another Polars, or none, builds against it unchanged.
`cargo doc -p rheon-bank --open` in a checkout shows every call.

## Fit and serve a bank in Rust

The bank is fed a `Batch` of named columns and returns one `Output` for
each spec, a field for each quantity, as the Python bank returns a struct
column. A row's prediction comes from the state before its own target is
learned.

1. **Read a spec with `Spec::from_json`, or a list with
   `Spec::list_from_json`,** and build the bank with `Bank::new`.
2. **Make a `Batch` of `Column`s,** each borrowing a slice: `Column::f64`,
   `Column::str`, and the integer, `bool` and temporal types.
3. **Call `fit_predict` to predict each row, then learn it,** `fit` to
   learn alone, or `predict` to serve rows without learning. `predict` needs no
   target column.
4. **Read a field with `out[i].field("pred_y")` and its values with
   `f64_at(row)`,** which is `None` on a row with no value.
5. **Save the state with `save_bytes` or `save`, and load it with
   `Bank::load_bytes` or `Bank::load`.**

This code is the crate's own documentation example, which `cargo test -p
rheon-bank --doc` compiles and runs. It fits `y = 1 + 2x` on 20 rows,
resumes from the saved bytes, and serves a row:

```rust
use rheon_bank::{Bank, Batch, Column, Spec};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. The JSON of a spec. No `clock` column means a row-count clock,
    // so `half_life` is in rows.
    let spec = Spec::from_json(r#"{
        "name": "ridge",
        "model": {"type": "ewridge", "ridge": 1e-6},
        "targets": ["y"],
        "features": ["x"],
        "half_life": 20.0,
        "min_weight": 3.0
    }"#)?;
    let mut bank = Bank::new(vec![spec])?;

    // 2. Two batches of columns.
    let x: Vec<f64> = (0..40).map(|i| (i % 5) as f64).collect();
    let y: Vec<f64> = x.iter().map(|x| 1.0 + 2.0 * x).collect();
    let first = Batch::new(&[Column::f64("x", &x[..20]), Column::f64("y", &y[..20])])?;

    // 3 and 4. `pred_y` is missing until `min_weight` rows are in.
    let out = bank.fit_predict(&first)?;
    let pred = out[0].field("pred_y").unwrap();
    assert_eq!(pred.f64_at(0), None);
    assert!((pred.f64_at(19).unwrap() - 9.0).abs() < 1e-4, "x = 4, so y = 9");

    // 5. A bank loaded from the saved bytes goes on with the same output.
    let bytes = bank.save_bytes()?;
    let mut resumed = Bank::load_bytes(&bytes, None)?;
    let rest = Batch::new(&[Column::f64("x", &x[20..]), Column::f64("y", &y[20..])])?;
    assert_eq!(bank.fit_predict(&rest)?, resumed.fit_predict(&rest)?);

    // 3. Scoring alone learns nothing, and needs no target.
    let score = Batch::new(&[Column::f64("x", &[2.0])])?;
    let pred = resumed.predict(&score)?;
    assert!((pred[0].field("pred_y").unwrap().f64_at(0).unwrap() - 5.0).abs() < 1e-4);
    Ok(())
}
```

## Serve a bank fitted in Python

A state file holds its specs, so a bank fitted in Python loads in Rust
with nothing else. Each column is read as the Polars type of the same name
would be, so give each column in the type the Python bank was given it:
an integer clock in its own width, a `Datetime` clock in its unit and zone.

1. **Fit and save the bank in Python** with `bank.save(path)`.
2. **Load it in Rust with `Bank::load(path, None)`.** Pass the specs in
   place of `None` to refuse a state whose specs differ from them.
3. **Serve new rows with `predict`, or go on learning with
   `fit_predict`.**

This code fits the same relation in Python and saves the bank:

```python
import polars as pl
from rheon import polars as rp

# y = 1 + 2x on 40 rows, saved to a parquet file.
x = [float(i % 5) for i in range(40)]
pl.DataFrame({"x": x, "y": [1.0 + 2.0 * v for v in x]}).write_parquet("line.parquet")

# 1. Fit the bank and save it.
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x"], half_life=20.0, min_weight=3.0)
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("line.parquet"))
bank.save("ridge.state")

# The prediction at x = 2, which the Rust program below gives too.
print(f"{bank.predict(pl.DataFrame({'x': [2.0]}))['ridge'].struct.field('pred_y')[0]:.6f}")
```

```text
5.000000
```

and the Rust program loads it and serves the same row (2. and 3.):

```rust
use std::path::Path;

use rheon_bank::{Bank, Batch, Column};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bank = Bank::load(Path::new("ridge.state"), None)?;
    let row = Batch::new(&[Column::f64("x", &[2.0])])?;
    let out = bank.predict(&row)?;                          // learns nothing, needs no target
    println!("{:?}", out[0].field("pred_y").and_then(|f| f.f64_at(0)));
    Ok(())
}
```

The crate's numbers are the Python package's to the bit, and the two read
and write each other's state files byte for byte.

## Make window and Fourier features in Rust

A bank fitted in Python on columns that `rp.stream.with_windows` and
`rp.ops.fourier` computed needs the same columns in Rust. The crate runs
both, with the Python package's numbers to the bit.

1. **Write the window run's configuration as JSON:** a list of formulas,
   each a name and a compact tree such as `["ewm_mean", ["col", "x"],
   {"half_life": "10m"}]`, and the clock settings `with_windows` takes,
   such as `"clock": "t"` and `"gap_cap": "1h"`. The tree is the form a
   spec's formula target takes, the same in every release.
2. **Build the run with `Windows::new(config, &batch)`** and feed each
   batch to `feed`, which returns the rows it resolved with a column for
   each formula. A row whose formula looks ahead comes out in a later
   batch, once the rows that resolve it have come.
3. **Add the Fourier terms with `ops::fourier` or
   `ops::calendar_fourier`,** which return the batch with the terms
   added, named as the Python functions name them.
4. **Feed the result to the bank.** Read any column with
   `batch.field(name)`.
5. **At the end of the stream call `finish`,** or, to go on later,
   `settle` and then `save_bytes`; `Windows::load_bytes` goes on from
   those bytes, as `with_windows(load_state=...)` does.

## Recover from a refused batch

A batch the bank refuses, such as one whose clock steps back, returns
an `Error` whose `kind()` says why, and leaves the bank as it was. One
refusal is found only after the bank has learned part of the batch: a
window past its budget under `drift_action = "reset"`. The bank is then
broken.

1. **On an `Err`, call `bank.is_broken()`.**
2. **If it is false, correct the batch and feed it again.**
3. **If it is true, load the last saved state or build a new bank.** A
   broken bank refuses every further `fit`, `predict`, `fit_predict` and
   `save_bytes` call.

## Check the result

**Serve a few rows in both languages from the same state file, and
compare the predictions**, as the example above does at `x = 2`.

| what you see | what it means | what to do |
|---|---|---|
| an error of kind `ColumnNotFound` | a column a spec reads is not in the batch; the message lists those it has | add the column, named as the spec names it |
| an error of kind `WrongType` | a column's type is not one its role reads, such as text for a feature | build the column as the Python bank was given it |
| an error of kind `State` | not a bank's state, a state a newer build wrote, or specs other than the ones passed | load a state this build wrote, or pass the state's own specs |
| an error of kind `Refused` | the bank refused a row, such as a clock that steps back in a group | correct the batch; if `is_broken()` is true, reload the last state |
| a `pred_y` of `None` | the row is withheld, as in Python, such as before `min_weight` rows are in | read the output's `withheld_reason` field |
| two different Polars versions in the program's build | the program uses a Polars other than the one the crate pins | nothing: Cargo keeps the two apart, and the plain columns pass no Polars value between them |

A checkpoint that `rp.stream.save_checkpoint` writes loads with the
crate's `checkpoint::load`, as [Checkpoint a pipeline of
stages](checkpoint-a-pipeline-of-stages.md) shows. The crate's
documentation, `cargo doc -p rheon-bank --open`, gives every call and the
`arrow` module, the same bank over Arrow arrays.
