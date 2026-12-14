<!-- kind: how-to -->
# Merge streams by the clock

Interleave multiple clock-ordered streams — such as separate quote and trade Parquet files — into one globally clock-ordered stream with `rp.stream.merge`. Carry each stream's latest values forward with ages, resume cleanly across file cuts, or aggregate merged ticks into bars.

## Prerequisites

Prepare the library and clock-ordered input streams:

- rheon installed with Polars.
- Each input stream sorted globally in [clock](../GLOSSARY.md#time) order across all rows and groups ([Put rows in clock order](put-rows-in-clock-order.md)). Float clock values must be finite and at most `1e100` in magnitude ([the range of numbers](../DATA-QUALITY.md#the-range-of-numbers)).
- One clock column sharing the exact same name and dtype across every stream (identical time unit and time zone on `Datetime`). Any shared column present in multiple streams must have one dtype across all of them.

## Merge the streams

`rp.stream.merge` reads one chunk from each input stream at a time and emits the earliest row across all stream heads, keeping memory proportional to one chunk per stream regardless of total dataset size.

1. **Call `rp.stream.merge` with your streams and `clock=`.** Pass a `dict` mapping stream names to frames (tagging each row's `source` column), or pass frames positionally (tagged `"0"`, `"1"`, and so on). Lazy inputs return a lazy query that streams straight into a window or model stage.
2. **Pass `group=` when a bank groups rows** so `merge` validates per-group clock ordering ([Check that it worked](#check-that-it-worked)) and scopes `carry` per group.
3. **Read the merged columns.** Output includes the union of all input columns (null where absent from a row's stream) followed by `source`. On tied timestamps, streams appear in the order passed, preserving within-stream row order. That order decides what `carry` hands a row at a tie: passing quotes before trades lets a trade carry a same-stamp quote (age `0`), whereas passing trades first carries the prior quote. On coarse timestamps, a quote sharing a trade's stamp often arrived after the trade. Pass the read-from stream after the reading stream, or filter to `<column>_age > 0`.

This recipe writes separate quote and trade Parquet files for two symbols and merges them lazily:

<details>
<summary>Generate synthetic input data (<code>quotes.parquet</code>, <code>trades.parquet</code>)</summary>

```python
from datetime import datetime

import polars as pl

def at(second):                                        # timestamp on 2024-05-02 09:30:<second>
    return datetime(2024, 5, 2, 9, 30, second)

# Write separate clock-ordered quote and trade Parquet files.
pl.DataFrame({                                         # clock-ordered quotes
    "symbol": ["AAA", "BBB", "AAA", "BBB", "AAA"],
    "ts": [at(0), at(1), at(3), at(3), at(6)],
    "bid": [10.00, 20.00, 10.01, 19.99, 10.02],
}).write_parquet("quotes.parquet")
pl.DataFrame({                                         # clock-ordered trades
    "symbol": ["AAA", "BBB", "AAA"],
    "ts": [at(2), at(3), at(5)],
    "price": [10.01, 20.00, 10.02],
    "size": [100, 50, 200],
}).write_parquet("trades.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Merge both lazy scans by ts with per-symbol clock checks.
streams = {"quotes": pl.scan_parquet("quotes.parquet"), "trades": pl.scan_parquet("trades.parquet")}
merged = rp.stream.merge(streams, clock="ts", group="symbol")    # 1 & 2. lazy merged stream
# Execute and inspect merged columns and tie ordering.
out = merged.collect()
print(out.columns)                                             # 3. union of columns plus the stream tag
for ts, symbol, source, bid, price in out.select("ts", "symbol", "source", "bid", "price").rows():
    print(ts.time(), symbol, source, bid, price)
```

```text
['symbol', 'ts', 'bid', 'price', 'size', 'source']
09:30:00 AAA quotes 10.0 None
09:30:01 BBB quotes 20.0 None
09:30:02 AAA trades None 10.01
09:30:03 AAA quotes 10.01 None
09:30:03 BBB quotes 19.99 None
09:30:03 BBB trades None 20.0
09:30:05 AAA trades None 10.02
09:30:06 AAA quotes 10.02 None
```

At `09:30:03`, both quotes precede the trade because `"quotes"` comes before `"trades"` in `streams`. Chain `merged.rheon.fit_predict(specs)` to fit models in the same streaming pass.

## Carry each stream's last value forward

**Pass `carry=` when rows from one stream need the latest value from another stream alongside its age**—such as attaching each symbol's prevailing bid to every trade while rejecting stale quotes.

1. **Pass the column name (or list of names) in `carry=`.** Wherever a carried column is null, `merge` fills in the latest non-null value seen within that `group` (matching Polars' `forward_fill`). Values remain null before a group's first observation.
2. **Read the companion `<c>_age` column.** It equals the current row's clock minus the clock of the row that supplied `<c>` (`0` on rows carrying their own value, a `Duration` on temporal clocks, and null while `<c>` is null).
3. **Apply a staleness cutoff in Polars,** such as `pl.col("bid_age") <= pl.duration(seconds=1)`.

This recipe attaches each symbol's latest bid to every trade and nulls bids older than 1 second:

```python
carried = rp.stream.merge(streams, clock="ts", group="symbol", carry="bid")   # 1. carry latest bid per symbol
trades = carried.filter(pl.col("source") == "trades").with_columns(
    pl.when(pl.col("bid_age") <= pl.duration(seconds=1))                   # 2 & 3. reject bids older than 1s
    .then(pl.col("bid"))
    .alias("fresh_bid"),
)
for ts, symbol, price, bid, age, fresh in trades.select(
    "ts", "symbol", "price", "bid", "bid_age", "fresh_bid"
).collect().rows():
    print(ts.time(), symbol, price, bid, age, fresh)
```

```text
09:30:02 AAA 10.01 10.0 0:00:02 None
09:30:03 BBB 20.0 19.99 0:00:00 19.99
09:30:05 AAA 10.02 10.01 0:00:02 None
```

Both `AAA` trades see a 2-second-old bid (nulled into `fresh_bid`), while `BBB`'s `09:30:03` trade receives its zero-age simultaneous quote because `"quotes"` precedes `"trades"`. Under `restart_after_step_back`, carried values reset whenever a stream starts a new day so stale prior-day quotes never leak forward. Saved merge states store one carried row per group regardless of stream length. Multi-group memory is bounded by `max_total_bytes`, which warns at the default `1 GiB` limit and refuses new groups past an explicit cap ([Bound memory](bound-memory.md)).

## Merge streams that arrive in parts

**Use `save_state=` and `load_state=` to resume a multi-stream merge across daily or incremental file cuts with bit-identical ordering:**

1. **Cut every input stream at the exact same clock boundary.** Cutting one stream before another lets subsequent parts deliver rows behind timestamps already emitted.
2. **Pass `save_state="merge.state"` on the first run.** `merge` emits every finalized row and buffers rows on the final timestamp inside the state, because a preceding stream's next part may still contribute tied rows at that timestamp.
3. **Pass `load_state="merge.state"` on the next run.** It flushes the held boundary rows in exact tie order before continuing.

This check splits both streams at `09:30:03` and verifies exact equality against the single-pass merge `out`:

```python
cut = at(3)                                                    # 1. cut all streams at the same timestamp
first = {k: pl.scan_parquet(f"{k}.parquet").filter(pl.col("ts") <= cut) for k in streams}
rest = {k: pl.scan_parquet(f"{k}.parquet").filter(pl.col("ts") > cut) for k in streams}
part1 = rp.stream.merge(first, clock="ts", group="symbol", save_state="merge.state").collect()  # 2. save boundary rows
part2 = rp.stream.merge(rest, clock="ts", group="symbol", load_state="merge.state").collect()   # 3. flush and continue
print([str(ts.time()) for ts in part1["ts"]])                  # 09:30:03 rows remain buffered in state
print([str(ts.time()) for ts in part2["ts"]])                  # buffered rows emit first in part 2
print(pl.concat([part1, part2]).equals(out))                   # exact match with single-pass merge
```

```text
['09:30:00', '09:30:01', '09:30:02']
['09:30:03', '09:30:03', '09:30:03', '09:30:05', '09:30:06']
True
```

To save a merge state atomically alongside window and model-bank states in one file, use `rp.stream.save_checkpoint` ([Checkpoint a pipeline of stages](checkpoint-a-pipeline-of-stages.md) and [Resume a window run](resume-a-window-run.md)).

## Aggregate a stream into bars

`rp.stream.bars` condenses a tick stream into tick, volume, dollar, or imbalance bars while keeping only one open bar per group in memory. Each bar closes once its row count, cumulative quantity, or signed imbalance reaches `threshold`. See [Aggregate ticks into bars](aggregate-ticks-into-bars.md) for choosing bar kinds, tick-rule imbalance bars, and multi-file resumption.

1. **Call `rp.stream.bars` with `clock`, `kind`, and `threshold`.** Use `kind="count"` for fixed-trade bars or `kind="sum"` with `quantity="size"` (or `pl.col("price") * pl.col("size")`) for volume and dollar bars that carry remainders across bars. Pass `kind="imbalance"` with a signed quantity (such as `rp.ops.tick_sign`) for imbalance bars.
2. **Define bar aggregates as keyword arguments** using Polars reductions (`first`, `last`, `min`, `max`, `sum`, `count`, `pl.len()`) and element-wise arithmetic (such as VWAP).
3. **Pass `final=True` at stream end** to emit the trailing incomplete bar (`complete=False`). Omit it when saving state for subsequent files (`save_state=`).
4. **Read the bar columns:** `group`, `bar` (per-group index), `time_open`, `time_close`, `complete`, and your named aggregates.

This recipe builds 200-share volume bars from six trades:

```python
from datetime import datetime

def at(second):                                        # timestamp on 2024-05-02 09:30:<second>
    return datetime(2024, 5, 2, 9, 30, second)

# Write six clock-ordered trades for AAA.
pl.DataFrame({
    "symbol": ["AAA"] * 6,
    "ts": [at(s) for s in (0, 1, 3, 4, 6, 8)],
    "price": [10.00, 10.02, 10.01, 10.03, 10.05, 10.04],
    "size": [100, 80, 150, 40, 120, 90],
}).write_parquet("aaa.parquet")

# 1 to 3. Close a bar every 200 shares traded, carrying overflow into the next bar.
volume_bars = rp.stream.bars(
    pl.scan_parquet("aaa.parquet"), clock="ts", kind="sum", threshold=200, quantity="size",
    group="symbol", final=True,                                      # emit trailing partial bar
    close=pl.col("price").last(),
    vwap=(pl.col("price") * pl.col("size")).sum() / pl.col("size").sum(),
    trades=pl.len(),
).collect()
# 4. Print each emitted bar.
for r in volume_bars.iter_rows(named=True):
    print(f"bar {r['bar']}: {r['time_open'].time()} to {r['time_close'].time()}, trades {r['trades']}, "
          f"close {r['close']:.2f}, vwap {r['vwap']:.3f}, complete {r['complete']}")
```

```text
bar 0: 09:30:00 to 09:30:03, trades 3, close 10.01, vwap 10.009, complete True
bar 1: 09:30:04 to 09:30:06, trades 2, close 10.05, vwap 10.045, complete True
bar 2: 09:30:08 to 09:30:08, trades 1, close 10.04, vwap 10.040, complete False
```

Bar 0 closes at `09:30:03` (`330` shares total), carrying `130` shares into bar 1, which closes at `09:30:06` (`490` shares total). Single trades larger than `threshold` stay whole in one bar. See [`bars`' API reference](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.bars).

## Key parameters

Control stream tagging, forward-filled columns, step-back handling, and resumable boundary buffers with these `rp.stream.merge` parameters:

| parameter | default | effect |
|---|---|---|
| `clock` | required | Clock column name sharing one identical dtype (and time unit/zone) across every input stream. |
| `source` | `"source"` | Name of the output column tagging which input stream supplied each emitted row. |
| `group` | `None` | Grouping column used for per-group clock validation and per-group `carry` state. |
| `carry` | `()` | Column name or list of names forward-filled per group alongside `<col>_age` staleness columns. |
| `on_step_back` | `"error"` | Set `"skip"` to drop rows whose clock steps back with a `ReadinessWarning` instead of stopping with an error. |
| `restart_after_step_back` | `None` | Clock step-back threshold that resets per-group merge and `carry` state (for example, at a new trading day). |
| `max_total_bytes` | `None` (`1 GiB` warning) | Byte cap across all groups' merge and `carry` states; refuses new groups once an explicit cap is exceeded (`float("inf")` removes the bound). |
| `group_close` | `None` | Set `"monotone"` when merged `group` keys only increase so earlier groups close and free their state automatically. |
| `save_state` / `load_state` | `None` | Persist buffered final-timestamp ties and `carry` rows across incremental file cuts. |

## Check that it worked

**Verify `source` tags and clock monotonicity across resumed parts.** Every row identifies its originating stream and the merged clock never decreases within a group.

| what you see | what it means | what to do |
|---|---|---|
| step-back error naming one input stream and row | that input stream is not globally sorted by `clock` | sort that stream by `clock`; pass `restart_after_step_back` for legitimate day resets, or `on_step_back="skip"` to drop late rows with a `ReadinessWarning` |
| clock-kind mismatch error naming two streams | clock columns differ in dtype, time unit, or time zone | cast every stream's clock to one dtype, such as `pl.col("ts").dt.cast_time_unit("us")` |
| column dtype conflict across streams | two streams share a column name with incompatible dtypes | cast to a common dtype or rename one column before merging |
| merged step-back error on resume | streams were cut at unequal timestamps or reset at different points | cut every stream at one shared clock value and align `restart_after_step_back` resets |
| fewer rows emitted when using `save_state` | rows on the final timestamp are held until the next part confirms no earlier-listed ties arrive | resume the next part with `load_state=`, which emits those rows first |
| null carried column after prior non-null observations | row belongs to another `group` or a newly reset day under `restart_after_step_back` | ensure `group=` matches your downstream grouping; each reset day waits for its own first observation |

To sample asynchronous series onto a synchronized refresh-time grid instead of keeping every tick interleaved, switch to `rp.stream.refresh_time` in [Align series that tick at their own times](align-series-that-tick-at-their-own-times.md). For tick, volume, dollar, or imbalance bars from one stream, see [Aggregate ticks into bars](aggregate-ticks-into-bars.md).

## Next steps

Extend this workflow with these related guides and references:

- [Align series that tick at their own times](align-series-that-tick-at-their-own-times.md) — synchronize asynchronous streams onto refresh-time bars for multivariate models.
- [Aggregate ticks into bars](aggregate-ticks-into-bars.md) — build volume, dollar, and tick-rule imbalance bars with resumable bar state.
- [Checkpoint a pipeline of stages](checkpoint-a-pipeline-of-stages.md) — save `merge`, window, and model-bank states together in one atomic checkpoint.
- [`rp.stream.merge`](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.merge) and [`rp.stream.bars`](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.bars) API references — complete parameter signatures and memory-cap notes.
