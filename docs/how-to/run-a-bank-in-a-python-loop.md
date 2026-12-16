<!-- kind: how-to -->
# Run a bank in a Python loop

Drive a [`ModelBank`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank) directly from your own Python loop when you want to inspect model state between chunks, evict idle groups, or hand saved state off to a Rust service.

A [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) fits one model per [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) and [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) over the same rows. Holding the `ModelBank` object directly lets you pass each [chunk](../GLOSSARY.md#the-model-bank-and-what-it-reads) explicitly and query coefficients, summaries, or memory between chunks ([Inspect a bank](inspect-a-bank.md)). To keep everything inside one Polars pipeline instead, see [Run a bank in a query](run-a-bank-in-a-query.md).

## Prerequisites

Prepare the library, input data, and specs before writing the loop:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. These examples read `df` (400 rows on clock `t`, cycling through stocks `b0` to `b3` in `stock_id`) and `ticks.parquet`, the same rows on disk. Planted `y` is `1 + 2·x0 − x1` plus noise.
- One or more specs describing the models to fit.

## Feed the bank in a loop

Construct the bank once, stream chunks through it in clock order, and inspect or save state whenever needed.

**Feed learning calls from one thread at a time; concurrent `predict` calls are safe.** Because learning mutates one ordered stream, calling a learning method while another thread is using the bank raises `RuntimeError`. Wait for the active call to finish, or give each thread its own `ModelBank`. Read-only `predict` calls learn nothing and may run concurrently from any number of threads.

**Check `bank.is_broken` if a chunk fails mid-chunk.** Most refusals reject the whole chunk before changing any model, leaving `bank.is_broken` as `False`. If a failure stops partway through a chunk, `bank.is_broken` turns `True`. Every subsequent call — including `coef`, `summary`, `groups`, `drop_groups`, and `save` — then raises `ValueError` until you reload a saved state or create a new bank.

1. **Create the bank with `rp.ModelBank(specs)`.** Pass `max_total_bytes=` to cap total state memory across groups, and check live usage anytime with `bank.total_bytes()` ([Bound a run's memory](bound-memory.md)).
2. **Stream chunks with `bank.fit_predict_batches(query, chunk_size=...)`.** It reads a lazy query or `DataFrame` in chunks and yields each chunk with one output column appended per spec. If you already hold individual frames, pass each to `bank.fit_predict(chunk)` (or `bank.fit(query)` to learn without returning outputs).
3. **Inspect the bank between chunks** using methods like `bank.coef()` and `bank.rows_fed`.
4. **Save the bank when finished** with `bank.save(path)`.

This loop reads `ticks.parquet` in 100-row chunks and prints stock `b0`'s estimated `x0` slope after each chunk (using `ticks.parquet` from [Example data](../EXAMPLE-DATA.md)):

```python
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"],
                       clock="t", half_life=600.0, gap_cap=300.0, group="stock_id")
bank = rp.ModelBank([spec])                                # start with an empty bank
for out in bank.fit_predict_batches(pl.scan_parquet("ticks.parquet"), chunk_size=100):   # stream 100 rows per chunk
    # Inspect stock b0's current x0 slope between chunks.
    x0 = bank.coef().filter(pl.col("group") == "b0", pl.col("term") == "x0")["coef"][0]
    print(f"after {bank.rows_fed} rows: b0's coefficient on x0 is {x0:.3f}")
bank.save("bank.state")                                    # atomic write: temporary file followed by rename

# For custom chunk loops: for chunk in pl.scan_parquet("ticks.parquet").collect_batches(): bank.fit_predict(chunk)
# To learn state without keeping per-row outputs: rp.ModelBank([spec]).fit(query)
```

```text
after 100 rows: b0's coefficient on x0 is 2.105
after 200 rows: b0's coefficient on x0 is 2.055
after 300 rows: b0's coefficient on x0 is 2.087
after 400 rows: b0's coefficient on x0 is 2.023
```

## Drop the groups that have gone quiet

**In long-running services, evict inactive groups periodically with `bank.drop_groups`.** By default a bank retains every group it has ever seen. Dropping a group frees its state; if that group key appears again, it starts over with nothing learned.

1. **List active groups with `bank.groups()`.** Its `clock_last` column preserves the clock's native dtype (`Datetime` with unit and time zone, native integer width, or `Float64`).
2. **Filter for stale groups** by comparing `clock_last` against a cutoff in the same clock units.
3. **Remove them with `bank.drop_groups(...)`,** which returns the number of group models dropped.

To sweep by the clock alone, pass `before=` and skip steps 2 and 3: `bank.drop_groups(before=cutoff)` drops every group whose `clock_last` is before `cutoff`, with `cutoff` a value of the clock column's type (a number, an integer, a `datetime`, a `date` or a `timedelta`). A group whose last clock is exactly `cutoff` stays. The result is the one `drop_groups` leaves for the keys of `bank.groups().filter(pl.col("clock_last") < cutoff)`, to the bit.

Because the four stocks in `df` take turns row by row, each has a different `clock_last` (using `df` and `ticks.parquet` from [Example data](../EXAMPLE-DATA.md)):

```python
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"],
                       clock="t", half_life=600.0, gap_cap=300.0, group="stock_id")
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("ticks.parquet"))
for group, rows, clock_last in bank.groups().select("group", "rows_fed", "clock_last").iter_rows():   # inspect active groups
    print(f"{group}: {rows} rows, the last at t = {clock_last:.0f}")
now = df["t"].max()                                        # latest clock value (use a datetime on temporal clocks)
stale = bank.groups().filter(pl.col("clock_last") < now - 2)   # groups idle for more than 2 units of t
print(f"dropped {bank.drop_groups(stale['group'])}; left: {bank.groups()['group'].to_list()}")   # drop idle groups
```

```text
b0: 100 rows, the last at t = 396
b1: 100 rows, the last at t = 397
b2: 100 rows, the last at t = 398
b3: 100 rows, the last at t = 399
dropped 1; left: ['b1', 'b2', 'b3']
```

Stock `b0` last ticked at `t = 396` — more than 2 units behind `t = 399` — so it is dropped while `b1`, `b2`, and `b3` remain.

## Run the same loop from a Rust program

Use the `rheon-bank` Rust crate to run or serve the exact same bank without Python. It executes the same Rust engine on plain slices, matches Python outputs bit for bit, and shares JSON specs and binary state files byte for byte. For full setup and error handling, see [Run a bank from Rust](run-a-bank-from-rust.md).

1. **Export specs and state from Python** with `rheon.spec.to_json(specs)` and `ModelBank.save` (`bank.save(path)`).
2. **Add `rheon-bank` to `Cargo.toml` pinned to a release tag.** The crate lives in the repository rather than on crates.io.
3. **Load specs and state in Rust** via `Spec::list_from_json` and `Bank::load_bytes`, then pass `Batch` inputs to `fit_predict`, `fit`, or `predict`.
4. **Browse full Rust API docs** with `cargo doc -p rheon-bank --open` in a local checkout, including which interfaces depend on the pinned Polars version.

Export the spec JSON and fitted state from Python (using `ticks.parquet` from [Example data](../EXAMPLE-DATA.md)):

```python
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"],
                       clock="t", half_life=600.0, gap_cap=300.0, group="stock_id")
with open("specs.json", "w") as f:                        # write specs JSON for rheon-bank
    f.write(rp.spec.to_json([spec]))
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("ticks.parquet"))
bank.save("ridge.state")                                   # binary state shared byte for byte with Rust
```

Add the crate in `Cargo.toml` pinned to the matching release tag:

```toml
[dependencies]
rheon-bank = { git = "https://github.com/rheon-dev/rheon", tag = "<release tag>" }
```

Load the state and score a single row for stock `b1` in Rust:

```rust
use rheon_bank::{Bank, Batch, Column, Spec};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let specs = Spec::list_from_json(&std::fs::read_to_string("specs.json")?)?;
    let bank = Bank::load_bytes(&std::fs::read("ridge.state")?, Some(specs.as_slice()))?;
    let row = Batch::new(&[
        Column::f64("t", &[400.0]),
        Column::str("stock_id", &["b1"]),
        Column::f64("x0", &[0.5]),
        Column::f64("x1", &[-0.2]),
    ])?;
    let out = bank.predict(&row)?;                         // score without learning; no target column needed
    println!("pred_y {:?}", out[0].field("pred_y").and_then(|f| f.f64_at(0)));
    Ok(())
}
```

## Key parameters

Control parallelism, memory bounds, streaming batch sizes, and group eviction on `ModelBank` with these parameters:

| parameter | default | effect |
|---|---|---|
| `specs` (`ModelBank`) | required | Iterable of spec dicts fitted together over each chunk in one pass. |
| `threads` (`ModelBank`) | `None` (one per core) | Worker threads shared across specs and groups inside each chunk (also capped by `RHEON_MAX_THREADS`). |
| `max_total_bytes` (`ModelBank`) | `None` (`1 GiB` warning floor) | Bank-wide state memory cap across all specs and groups; set explicitly to refuse chunks past the cap (inspect via `bank.total_bytes()`). |
| `chunk_size` (`fit_predict_batches`) | `None` (Polars default) | Target rows per yielded batch when streaming a lazy query or `DataFrame`. |
| `closed_groups` (`fit_predict_batches`) | `None` | Optional file path archiving groups evicted by `group_close` while streaming. |
| `keys` (`drop_groups`) | required unless `before` is given | Group key or iterable of keys to evict from state (optionally scoped to one `spec`). |
| `before` (`drop_groups`) | `None` | A clock value of the clock column's type; evicts every group whose `clock_last` is before it (a group at exactly that clock stays), in the specs that read a clock column. Use it instead of `keys`, not with it. |

## Check the result

**Compare the estimated coefficients after each chunk against the planted truth.** In [Feed the bank in a loop](#feed-the-bank-in-a-loop), stock `b0`'s coefficient on `x0` tracks the planted slope `2` from the first chunk through the last, finishing at `2.023`.

| what you see | what it means | what to do |
|---|---|---|
| `RuntimeError` during a learning call | two threads called learning methods on the same `ModelBank` concurrently | serialize learning calls on one thread, or give each thread its own `ModelBank` |
| `ValueError` on every call after a failed chunk | a mid-chunk failure left `bank.is_broken` set to `True` | reload the last saved state or create a new `ModelBank` |
| bank memory climbs steadily across long runs | every seen group remains in state until evicted | filter `bank.groups()` by `clock_last` and call `bank.drop_groups(...)`, or set `group_close` |
| `coef` appears only on chunk boundaries | default `coef_every` writes coefficients on each chunk's last row | pass an explicit `coef_every` on the spec, or read `bank.coef()` between chunks |

When you do not need between-chunk Python inspection or manual group eviction, stay inside one lazy Polars query as in [Run a bank in a query](run-a-bank-in-a-query.md). To run a bank directly from a shell script, see [Run a bank from the command line](run-a-bank-from-the-command-line.md).

## Next steps

Extend this workflow with these related guides and references:

- [Run a bank in a query](run-a-bank-in-a-query.md) — chain `.rheon.fit_predict` lazily inside Polars without an explicit Python loop.
- [Inspect a bank](inspect-a-bank.md) — query `bank.coef()`, `bank.summary()`, `bank.groups()`, and `bank.solve_failures()` between chunks.
- [Bound memory](bound-memory.md) — cap bank-wide state with `max_total_bytes` and drop closed groups cleanly.
- [Run a bank from Rust](run-a-bank-from-rust.md) — load exported JSON specs and binary state files directly in `rheon-bank`.
