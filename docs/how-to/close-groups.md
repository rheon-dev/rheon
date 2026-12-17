<!-- kind: how-to -->
# Close groups and read each one's row

Export each group's running sums once its rows end and free its state, keeping bank memory bounded when new group keys arrive indefinitely (such as day IDs, session IDs, or block numbers).

Without `group_close`, a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) retains every [group](../GLOSSARY.md#the-model-bank-and-what-it-reads)'s state until you call `bank.drop_groups`. With `group_close`, a group whose rows have ended becomes a [closed group](../GLOSSARY.md#saving-and-serving). The bank writes out its running sums (one row per half-life and per [Gram](../GLOSSARY.md#fitting-a-model)) and frees its state and any pending refit memory reservation.

## Prerequisites

Before you start, make sure you have:

- rheon, Polars, and NumPy installed, with [Example data](../EXAMPLE-DATA.md) built. The examples use `df` (400 rows with features `x0` and `x1`).
- A group column whose groups end in a way the bank can read: keys in strictly rising order (such as a block number), a `session` column's boundaries, a silence while the clock runs on, or a row a Boolean column flags.
- No `embargo`, `label_clock`, or [formula target](../GLOSSARY.md#fitting-a-model) on the spec. `group_close` is refused alongside delayed learning because buffered rows outlive the group's last input row.

## Close each group as its rows end

Choose the `group_close` mode that matches how your groups end:

| `group_close` | closes a group when | refused when |
|---|---|---|
| `"monotone"` | a strictly higher key arrives | a key is null, keys step downward (naming the offending row), or the key column is float or temporal (use Polars' `cast` to integer or text before the bank) |
| `"session"` | the group's `session` value changes | the spec omits `session` or sets `session_gap` |
| `["idle"]` with `group_idle=` | a row of any group of the spec is more than `group_idle` past the group's last row | a row of weight above 0 steps behind the newest clock the spec has read (naming the row), or the spec has no `clock` |
| `["flag"]` with `group_close_on=` | just after a row of weight above 0 that the flag column holds true at | the flag column is not a Boolean |

1. **Set `group=` and `group_close`** to `"monotone"` for rising keys, `"session"` for session-bounded spans, `["idle"]` with `group_idle=` for groups that fall silent, or `["flag"]` with `group_close_on=` for groups whose last row is marked. A list combines rules, such as `["session", "idle"]`; `"monotone"` stands alone.
2. **Feed rows as usual** with `fit_predict`, `fit`, or a query's `rheon.fit_predict`.
3. **Drain closed rows with `bank.closed_groups()`** in oldest-first order. Pass `drop=False` to inspect queued rows without removing them.

In every mode, the final group stays open because no later row proves it has ended. Read that final group with `bank.gram()`.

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

## Close a group the clock has left behind

Use `group_close=["idle"]` when groups have no order and no session column, but stop for good: a trader who leaves the book, a sensor that is unplugged, an order that is filled. A group closes at the first row of any group of the spec whose clock is more than `group_idle` past the group's own last row. The bank can only know a group is silent by reading the other groups' rows, so the spec's rows must be in clock order across its groups (ties allowed). A row behind the newest clock the spec has read is refused, naming the row.

1. **Set `group_close=["idle"]` and `group_idle=`** in clock units, or as a duration on a temporal clock such as `"30m"`. The comparison is a difference of clocks, in exact nanoseconds on a temporal clock: a row exactly `group_idle` past does not close the group, and one a nanosecond later does.
2. **Feed rows in clock order.** Sort by the clock before the bank, or merge sorted sources with `rp.stream.merge`.
3. **Drain closed rows with `bank.closed_groups()`.** Each closed row sits at the row that closed it, so the queue's order is the same whatever the chunking.

A group that comes back after its close starts a fresh model, exactly as if `bank.drop_groups` had been called just before the row that closed it. A row of weight 0 learns nothing and moves no clock, so it neither closes a group nor keeps one alive, and is not held to the clock order. To keep a quiet group alive, feed it a heartbeat row of weight above 0 with a null target. `summary()` counts the idle closes in `groups_closed_idle`.

In this example, `g1` stops at `t = 3` and the bank closes it at `t = 9`, the first row more than 5 past its last. It uses only the frame it builds:

```python
quotes = pl.DataFrame({
    "t": [0.0, 1.0, 2.0, 3.0, 6.0, 9.0, 10.0],
    "g": ["g0", "g1", "g0", "g1", "g0", "g0", "g1"],
    "x": [0.1, 0.4, 0.2, 0.5, 0.3, 0.4, 0.6],
    "y": [1.0, 2.0, 1.1, 2.1, 1.2, 1.3, 2.2],
})
spec = rp.spec.ewridge("m", targets=["y"], features=["x"], clock="t", half_life=10.0, gap_cap=100.0,
                       group="g", group_close=["idle"], group_idle=5.0)   # close a group 5 past its last row
bank = rp.ModelBank([spec])
bank.fit_predict(quotes)
print(bank.closed_groups().select("group", "rows_fed").rows())   # g1 closed at t = 9; its row at t = 10 starts afresh
print(bank.summary("m")["groups_closed_idle"][0])
```

```text
[('g1', 2)]
1
```

## Close a group at a flagged row

Use `group_close=["flag"]` when the data says where a group ends: an order's fill, a trade's settlement, a session's final bell. Name a `Boolean` column with `group_close_on=`. A row of weight above 0 that holds true there is predicted and learned, and then its group closes, with that row as the closed row's place in `bank.closed_groups()`. Rows of the group after it start a fresh model, exactly as if `bank.drop_groups` had been called just after the flagged row.

False and null close nothing. A row of weight 0 learns nothing, so a flag on one closes nothing either, and `summary()` counts it in `close_flags_ignored`. To settle a group without a last observation, flag a row of weight above 0 with a null target. The flag reads each group's own rows alone, so unlike `"idle"` it asks no order across groups. `["idle", "flag"]` combines both rules.

In this example, `o1`'s second row carries the flag, so the bank closes it there:

```python
orders = pl.DataFrame({
    "t": [0.0, 1.0, 2.0, 3.0],
    "g": ["o1", "o1", "o2", "o2"],
    "x": [0.1, 0.4, 0.2, 0.5],
    "y": [1.0, 2.0, 1.1, 2.1],
    "filled": [False, True, False, False],
})
spec = rp.spec.ewridge("m", targets=["y"], features=["x"], clock="t", half_life=10.0, gap_cap=100.0,
                       group="g", group_close=["flag"], group_close_on="filled")   # close at the fill
bank = rp.ModelBank([spec])
bank.fit_predict(orders)
print(bank.closed_groups().select("group", "rows_fed").rows())   # o1 closed with its two rows
```

```text
[('o1', 2)]
```

`bank.skip_learned` needs `"idle"` beside `"flag"`: a closed group is gone from the bank with its last clock, and only the order `"idle"` holds places its rows.

## Close groups in a window run or a merge

`rp.stream.with_windows` and `rp.stream.merge` keep state per key too: a window run its windows and running values, a merge each key's last clock and the values `carry=` fills. Over a pool of keys that come and go, that state grows with every key ever seen. Both take the same `group_close=["idle"]` with `group_idle=`, and `["flag"]` with `group_close_on=`, so their state is bounded by the keys live.

A closed group's next row starts it as a key never seen: the output is the same, to the bit and at any chunk size, as a run over the stream with that key's later rows renamed, but for a window that looks ahead. In a window run, its windows start empty, and the row operators that carry a value from one row to the next (`increment`, `tick_sign`, `run_length`, `ewm_profile`) start over. A window that looks ahead ends at the close, as one does at a gap past `gap_cap`, where the renamed run leaves the old key's window open until its own gap or the end of the stream: the two agree where the gap comes first (`gap_cap` at most `group_idle`), and differ whenever `gap_cap` is above `group_idle`, and under `"flag"`. In a merge, its order check and its carried values start over. Each rule reads as it does in the bank. A merge's flag column may sit in some of its inputs alone: an input without it closes no group.

1. **Set `group_close=["idle"]` and `group_idle=`, or `["flag"]` and `group_close_on=`,** beside `group=`. A list combines them. A merge also takes `"monotone"`, alone.
2. **Feed rows in clock order across groups under `"idle"`.** Both refuse `"idle"` beside `restart_after_step_back`, and a merge resumed from a saved state refuses a row behind the newest clock it merged. A window run refuses `group_close` beside `on_step_back="skip"` (a group's skipped rows are counted in the state a close drops) and beside the cross-group operators (a close inside a stamp would leave its rows); a merge refuses `"idle"` beside `on_step_back="skip"`.

In this example, `g1` stops at `t = 3`, so its row at `t = 10` starts over: its `increment` is null, and the merge carries no `size` into it. It uses only the frames it builds:

```python
quotes = pl.DataFrame({
    "t": [0.0, 1.0, 2.0, 3.0, 6.0, 9.0, 10.0],
    "g": ["g0", "g1", "g0", "g1", "g0", "g0", "g1"],
    "x": [0.1, 0.4, 0.2, 0.5, 0.3, 0.4, 0.6],
})
out = rp.stream.with_windows(quotes, clock="t", gap_cap=100.0, group="g",
                             group_close=["idle"], group_idle=5.0,   # close a key 5 past its last row
                             step=rp.ops.increment("x"))
print(out.filter(pl.col("g") == "g1").select("t", pl.col("step").round(3)).rows())

trades = pl.DataFrame({"t": [0.5, 2.5, 9.5], "g": ["g1", "g1", "g1"], "size": [3.0, None, None]})
merged = rp.stream.merge({"quotes": quotes, "trades": trades}, clock="t", group="g", carry="size",
                         group_close=["idle"], group_idle=5.0)
print(merged.filter(pl.col("g") == "g1").select("t", "size").rows())
```

```text
[(1.0, None), (3.0, 0.1), (10.0, None)]
[(0.5, 3.0), (1.0, 3.0), (2.5, 3.0), (3.0, 3.0), (9.5, None), (10.0, None)]
```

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
| `group_close` (on spec, `with_windows`, `merge`) | `None` | Closes groups automatically on rising keys (`"monotone"`), session boundaries (`"session"`), silence (`["idle"]`), or a flagged row (`["flag"]`); a list combines `"session"`, `"idle"` and `"flag"`. |
| `group_close_on` (on spec, `with_windows`, `merge`) | `None` | Under `"flag"`, the `Boolean` column whose true rows of weight above 0 close their group just after they are learned. |
| `group_idle` (on spec, `with_windows`, `merge`) | `None` | Under `"idle"`, how far past a group's last row of weight above 0 the clock must move before the group closes; clock units, or a duration on a temporal clock. |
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
| `ValueError` under `"idle"` naming a row behind the newest clock | a row of weight above 0 arrived after a later row of another group | sort the input by the clock, or merge sorted sources, before the bank |
| a flagged group does not close, and `close_flags_ignored` counts | the flag is on a row of weight 0 | flag a row of weight above 0, with a null target if it carries no observation |
| a group under `"idle"` never closes | it has had only rows of weight 0 since it closed, or no later row is more than `group_idle` past it | feed rows of weight above 0, or drop it with `bank.drop_groups` |

When group keys interleave indefinitely rather than closing in order, close silent ones with `group_close=["idle"]`, free inactive keys manually with `bank.drop_groups`, or enforce a bank cap in [Bound a run's memory](bound-memory.md).

## Next steps

Extend this workflow with related guides and references:

- [Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md) — accumulate weekly Grams with `group_close="monotone"` and pool blocks afterward.
- [Read Grams from saved files](read-grams-from-saved-files.md) — unpack saved closed rows with `rp.gram.from_row` or plain NumPy.
- [Repair and score a correlation matrix](repair-and-score-a-correlation-matrix.md) — clean and evaluate correlation matrices unpacked from closed rows.
- [Bound a run's memory](bound-memory.md) — cap total bank state when active groups grow across chunks.
