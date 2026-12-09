<!-- kind: how-to -->
# Close groups and read each one's row

Export each group's running sums once its rows end and free its state, keeping bank memory bounded when new group keys arrive indefinitely (such as day IDs, session IDs, or block numbers).

Without `group_close`, a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) retains every [group](../GLOSSARY.md#the-model-bank-and-what-it-reads)'s state until you call `bank.drop_groups`. With `group_close`, a group whose rows have ended becomes a [closed group](../GLOSSARY.md#saving-and-serving). The bank writes out its running sums (one row per half-life and per [Gram](../GLOSSARY.md#fitting-a-model)) and frees its state and any pending refit memory reservation.

## Prerequisites

Before you start, make sure you have:

- rheon, Polars, and NumPy installed, with [Example data](../EXAMPLE-DATA.md) built. The examples use `df` (400 rows with features `x0` and `x1`).
- A group column whose keys end either in strictly rising order (such as a block number or a date cast to an integer) or at boundaries marked by a `session` column.
- No `embargo`, `label_clock`, or [formula target](../GLOSSARY.md#fitting-a-model) on the spec. `group_close` is refused alongside delayed learning because buffered rows outlive the group's last input row.

## Close each group as its rows end

Choose the `group_close` mode that matches how your groups end:

| `group_close` | closes a group when | refused when |
|---|---|---|
| `"monotone"` | a strictly higher key arrives | a key is null, keys step downward (naming the offending row), or the key column is float or temporal (use Polars' `cast` to integer or text before the bank) |
| `"session"` | the group's `session` value changes | the spec omits `session` or sets `session_gap` |

1. **Set `group=` and `group_close`** to `"monotone"` for rising keys or `"session"` for session-bounded spans.
2. **Feed rows as usual** with `fit_predict`, `fit`, or a query's `rheon.fit_predict`.
3. **Drain closed rows with `bank.closed_groups()`** in oldest-first order. Pass `drop=False` to inspect queued rows without removing them.

In both modes, the final group stays open because no later row proves it has ended. Read that final group with `bank.gram()`.

**Under `"monotone"`, integer keys sort numerically while `String` and `Categorical` keys sort lexicographically, so `"9"` sorts after `"10"`.** Polars' `sort` follows the same rule, so sort the input by the group key before passing it to the bank.

**Each closed row matches `bank.gram()` to the bit just before closure**, storing its matrix packed as an upper triangle alongside `rows_fed`, `rows_learned`, `clock_min`, and `clock_max`. Models with coefficients include `coef`, `ew_cov` with `pca` adds its eigendecomposition, and `marginal` writes its pairs.

In this example, `block` increments every 100 rows, closing blocks 0 through 2 while leaving block 3 open. Calling `rheon.gram.from_row` converts a closed row back into the dictionary format `gram()` returns so every `rheon.gram` helper works on it. It uses `df` from [Example data](../EXAMPLE-DATA.md):

```python
# 1. Fit one unweighted covariance Gram per 100-row block and close completed blocks.
blocks = rp.spec.ew_cov("cov", features=["x0", "x1"], lam=1.0,   # lam=1.0 disables decay
                        group="block", group_close="monotone")   # close a block once a higher block arrives
by_block = df.with_columns(block=pl.int_range(pl.len()) // 100)   # rising block ID every 100 rows

# 2 and 3. Stream the frame and drain closed blocks (0, 1, and 2).
bank = rp.ModelBank([blocks])
bank.fit_predict(by_block)
closed = bank.closed_groups()          # one row per closed block (one half-life, one Gram)
print(closed.select("group", "rows_fed", "rows_learned").rows())

first = rp.gram.from_row(closed.head(1))   # unpack block 0 into the dict format gram() returns
print(f"{rp.gram.correlation(first)[0, 1]:.3f}")   # compute corr(x0, x1) in block 0 via rp.gram
```

```text
[('0', 100, 100), ('1', 100, 100), ('2', 100, 100)]
0.021
```

**Unread closed rows stay queued in the bank until `bank.closed_groups()` drains them.** Saved state files include unread rows, so chunked loops that save state between chunks lose nothing. Drain closed rows periodically to keep state size bounded.

## Write the closed rows to a file

Passing `closed_groups=` drains the bank's queue after every chunk so neither the bank nor its saved state retains closed rows. In Python, the process collects drained rows and writes the output file atomically via a temporary file and rename once chunks end, so an interrupted write never leaves a torn file on disk. Memory grows only with the count of closed groups, never with row count. Both `fit` and `fit_predict_batches` still flush the file if a run stops early or fails, whereas `lf.rheon.fit_predict` writes it only after the final chunk completes. The command line streams closed rows out as it runs.

1. **Pass a destination path to `closed_groups=`** on `lf.rheon.fit_predict`, `fit_predict_batches`, or `fit`, or pass `--closed-groups` to the command line ([Closed groups to a sidecar file](../RUNNER.md#closed-groups-to-a-sidecar-file)).
2. **Run the query or bank.** Paired with `fit`, which skips per-row output, a larger-than-memory stream reduces directly to one summary row per closed block.

This example writes the blocked stream to Parquet, fits it lazily with `fit`, and writes closed blocks to `blocks.parquet` using `df` from [Example data](../EXAMPLE-DATA.md):

```python
blocks = rp.spec.ew_cov("cov", features=["x0", "x1"], lam=1.0, group="block", group_close="monotone")
df.with_columns(block=pl.int_range(pl.len()) // 100).write_parquet("by_block.parquet")   # write blocked stream to disk
rp.ModelBank([blocks]).fit(pl.scan_parquet("by_block.parquet"), closed_groups="blocks.parquet")   # 1 & 2: fit lazily and save closed blocks
print(pl.read_parquet("blocks.parquet").select("group", "rows_fed").rows())
```

```text
[('0', 100), ('1', 100), ('2', 100)]
```

## Key parameters

Control when groups close and how closed summary rows leave the bank with these main parameters:

| parameter | default | effect |
|---|---|---|
| `group_close` (on spec) | `None` | Closes groups automatically on rising keys (`"monotone"`) or session boundaries (`"session"`). |
| `closed_groups` (on `fit` / `fit_predict`) | `None` | Drains closed rows after each chunk and writes them atomically to a Parquet file on completion. |
| `drop` (on `bank.closed_groups`) | `True` | Removes returned rows from the bank's queue; set `False` to peek without clearing the queue. |
| `spec` (on `bank.closed_groups`) | `None` | Filters drained closed rows to a single spec name when the bank holds multiple specs. |

## Check that it worked

**Compare a closed row against `bank.gram()` on a separate bank fed only that group's rows.** The packed `means`, `comoments`, and `weight_sum` match to the bit. This check uses `blocks`, `by_block`, and `closed` from [Close each group as its rows end](#close-each-group-as-its-rows-end):

```python
# Fit block 0 alone so it stays open, then compare its packed Gram with the closed row.
open_bank = rp.ModelBank([blocks])
open_bank.fit_predict(by_block.head(100))
still_open = open_bank.gram("cov", layout="packed")[0]
row = closed.row(0, named=True)
print(all(row[k] == still_open[k].tolist() for k in ["means", "comoments"]), row["weight_sum"] == still_open["weight_sum"])
```

```text
True True
```

| what you see | what it means | what to do |
|---|---|---|
| the final group is absent from `closed_groups()` | no later key or session arrived to prove the final group ended | read the final open group with `bank.gram()` |
| `ValueError` under `"monotone"` naming a row or dtype | keys stepped down, contained null, or used float or temporal dtypes | cast group keys to integer or zero-padded text and sort before the bank |
| `ValueError` refusing `group_close` on the spec | the spec also sets `embargo`, `label_clock`, or a formula target | remove delayed-learning options, or drop old keys manually with `bank.drop_groups` |
| bank memory or saved state keeps growing | unread closed rows remain queued inside the bank | drain `bank.closed_groups()` periodically or pass `closed_groups=` to write to disk |

When group keys interleave indefinitely rather than closing in order, free inactive keys manually with `bank.drop_groups` or enforce a bank cap in [Bound a run's memory](bound-memory.md).

## Next steps

Extend this workflow with related guides and references:

- [Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md) — accumulate weekly Grams with `group_close="monotone"` and pool blocks afterward.
- [Read Grams from saved files](read-grams-from-saved-files.md) — unpack saved closed rows with `rp.gram.from_row` or plain NumPy.
- [Repair and score a correlation matrix](repair-and-score-a-correlation-matrix.md) — clean and evaluate correlation matrices unpacked from closed rows.
- [Bound a run's memory](bound-memory.md) — cap total bank state when active groups grow across chunks.
