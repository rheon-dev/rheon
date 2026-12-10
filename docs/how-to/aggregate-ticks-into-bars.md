<!-- kind: how-to -->
# Aggregate ticks into bars

Aggregate raw trade streams into volume, dollar, tick, or imbalance bars with `rp.stream.bars`. Close each bar when cumulative activity reaches a threshold instead of fixed clock intervals, sign trades with `rp.ops.tick_sign`, and resume open bars across files.

## Prerequisites

Prepare the library and a clock-ordered trade stream:

- rheon installed with Polars, plus NumPy for the self-contained recipe data.
- Trade rows carrying a [clock](../GLOSSARY.md#time) column, `price`, and `size`, sorted in clock order within each group (such as symbol). Float clock values must be finite and at most `1e100` in magnitude ([the range of numbers](../DATA-QUALITY.md#the-range-of-numbers)).
- For imbalance bars without an explicit side column, familiarity with `.rheon.with_windows` ([Make features that look back over the stream](make-window-features.md)).

## Make volume and dollar bars

A volume or dollar bar closes on the trade that pushes cumulative quantity across the next multiple of `threshold`. Any overflow carries into the next bar so closures stay aligned to exact threshold multiples, while single trades exceeding `threshold` remain whole in one bar.

1. **Call `rp.stream.bars` with `clock`, `kind="sum"`, `threshold`, and `quantity`.** Pass `quantity="size"` for volume bars, `quantity=pl.col("price") * pl.col("size")` for dollar bars, or `kind="count"` for fixed-count tick bars.
2. **Specify bar aggregates as keyword arguments** using Polars reductions such as `first()`, `max()`, `min()`, `last()`, `sum()`, and `pl.len()`.
3. **Pass `group` when aggregating multiple symbols** so each symbol maintains its own bar sequence. For monotonically growing group keys (such as trading day), pass `group_close="monotone"` to drop closed groups immediately and stay within `max_total_bytes` (default `1 GiB`, with per-group state bounded by `max_state_bytes`, default `256 KiB`).
4. **Pass `final=True` when processing the complete stream** so the trailing incomplete bar emits with `complete` set to `False`. Omit `final=True` when saving state for more files.

This self-contained recipe simulates 6,000 trades and closes a bar every 50,000 shares:

<details>
<summary>Generate synthetic input data (<code>trades.parquet</code>)</summary>

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl

# Simulate 6,000 trades on 2024-05-02 with cent-grid prices and round-lot share sizes.
rng = np.random.default_rng(19)
n = 6_000
seconds = np.cumsum(rng.integers(1, 10, n))
ts = [datetime(2024, 5, 2, 9, 30) + timedelta(seconds=int(s)) for s in seconds]
price = np.round(50 + np.cumsum(rng.choice([-0.01, 0.0, 0.01], n, p=[0.3, 0.4, 0.3])), 2)
size = rng.integers(1, 20, n) * 100
pl.DataFrame({"ts": ts, "price": price, "size": size}).write_parquet("trades.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1, 2 & 4. Aggregate trades lazily into 50,000-share OHLCV bars.
ohlc = dict(
    open=pl.col("price").first(), high=pl.col("price").max(),
    low=pl.col("price").min(), close=pl.col("price").last(),
    volume=pl.col("size").sum(), trades=pl.len(),
)
volume_bars = rp.stream.bars(
    pl.scan_parquet("trades.parquet"), clock="ts", kind="sum", threshold=50_000,
    quantity="size", final=True, **ohlc,
).collect()
print(f"{volume_bars.height} bars, {volume_bars['trades'].mean():.1f} trades each on average")
for r in volume_bars.head(3).iter_rows(named=True):
    print(f"bar {r['bar']}: {r['time_open'].time()} to {r['time_close'].time()}, "
          f"{r['trades']} trades, volume {r['volume']}, carry {r['carry']:.0f}, close {r['close']}")
```

```text
121 bars, 49.6 trades each on average
bar 0: 09:30:06 to 09:34:38, 52 trades, volume 50400, carry 400, close 49.95
bar 1: 09:34:43 to 09:39:05, 54 trades, volume 50500, carry 900, close 49.91
bar 2: 09:39:10 to 09:42:39, 45 trades, volume 49700, carry 600, close 49.9
```

Bar 0 totals `50,400` shares and carries `400` into bar 1. Adding bar 1's `50,500` reaches `100,900` total and carries `900` into bar 2.

## Make imbalance bars from the tick rule

An imbalance bar closes whenever cumulative *signed* volume inside the open bar reaches `+threshold` or `−threshold`. When your feed omits trade direction, `rp.ops.tick_sign` applies the tick rule: `+1` on an uptick, `−1` on a downtick, and carrying the last nonzero sign across zero-price-change trades.

1. **Compute signed volume via `.rheon.with_windows`** (`rp.ops.tick_sign("price") * pl.col("size")`), because `bars` reads precomputed columns rather than evaluating window operators itself.
2. **Chain `rp.stream.bars` with `kind="imbalance"` and `quantity="signed"`.**
3. **Include `flow=pl.col("signed").sum()`** to record which side drove each closure.

This recipe builds 20,000-share imbalance bars from `trades.parquet`:

```python
# 1. Sign trade sizes using the tick rule in a streaming window pass.
signed = pl.scan_parquet("trades.parquet").rheon.with_windows(
    signed=rp.ops.tick_sign("price") * pl.col("size"), clock="ts", gap_cap="10m",
)
# 2 & 3. Close a bar whenever net signed flow hits +/- 20,000 shares.
imbalance = rp.stream.bars(
    signed, clock="ts", kind="imbalance", threshold=20_000, quantity="signed",
    final=True, close=pl.col("price").last(), flow=pl.col("signed").sum(), trades=pl.len(),
).collect()
print(f"{imbalance.height} bars")
for r in imbalance.head(3).iter_rows(named=True):
    print(f"bar {r['bar']}: {r['time_open'].time()} to {r['time_close'].time()}, "
          f"{r['trades']} trades, flow {r['flow']:+.0f}, close {r['close']}")
```

```text
28 bars
bar 0: 09:30:06 to 09:47:07, 200 trades, flow +20800, close 49.99
bar 1: 09:47:12 to 09:51:25, 51 trades, flow -21500, close 49.95
bar 2: 09:51:28 to 10:15:17, 281 trades, flow -20400, close 49.93
```

The opening trade has no prior price, so its tick sign is null and contributes zero flow. One-sided selling closes bar 1 in just `51` trades, while balanced trading stretches bar 2 to `281` trades.

## Make bars over a stream that arrives in parts

**Use `save_state=` and `load_state=` so any bar still open at the end of one file resumes seamlessly in the next file:**

1. **Pass `save_state="bars.state"` on every part except the final one** (with `final=False`, the default, so open bars persist in state without emitting prematurely).
2. **Pass `load_state="bars.state"` on the following part.**
3. **Pass `final=True` only on the part that closes the stream.**

This check splits `trades.parquet` at row 3,500 and verifies exact agreement with single-pass `volume_bars`:

```python
# Split trades.parquet into two incremental files.
trades = pl.read_parquet("trades.parquet")
trades.head(3_500).write_parquet("part1.parquet")
trades.slice(3_500).write_parquet("part2.parquet")

volume = dict(clock="ts", kind="sum", threshold=50_000, quantity="size", **ohlc)
first = rp.stream.bars(pl.scan_parquet("part1.parquet"), **volume, save_state="bars.state").collect()   # 1. save open bar
rest = rp.stream.bars(pl.scan_parquet("part2.parquet"), **volume, load_state="bars.state", final=True).collect()  # 2 & 3. resume and finalize
print(f"{first.height} bars, then {rest.height}; one run's bars: {pl.concat([first, rest]).equals(volume_bars)}")
```

```text
70 bars, then 51; one run's bars: True
```

## Key parameters

Configure bar closing rules, trailing behavior, and multi-group memory with these core `rp.stream.bars` parameters:

| parameter | default | effect |
|---|---|---|
| `kind` | required | Bar rule: `"count"` (fixed trade count), `"sum"` (cumulative positive `quantity`), or `"imbalance"` (net signed flow hitting `±threshold`). |
| `threshold` | required | Positive bar size (scalar, column name, or expression) that triggers each bar close. |
| `quantity` | `None` | Column name or Polars expression summed per bar; required for `"sum"` and `"imbalance"`, refused for `"count"`. |
| `final` | `False` | Emit trailing incomplete bars (`complete=False`) at stream end; leave `False` when saving state for more files. |
| `partial` | `"keep"` | Controls bars closed early by `session`, `gap_cap`, or `max_span` (`"keep"` emits with `complete=False`; `"drop"` discards them). |
| `group_close` | `None` | Set `"monotone"` for non-decreasing group keys to drop closed groups immediately under `max_total_bytes` (`1 GiB` default; `max_state_bytes` defaults to `256 KiB`). |

## Check the result

**Inspect `volume` (or your summed quantity) and `carry` across the opening bars:** each complete bar's running total lands on an exact multiple of `threshold` plus `carry`.

| what you see | what it means | what to do |
|---|---|---|
| error reporting a window operator inside `quantity` | `bars` does not evaluate `rp.ops` expressions directly | compute the operator with `.rheon.with_windows` first and pass its column name |
| trailing trades missing from output | the final incomplete bar remains buffered in state | pass `final=True` on the last chunk or file |
| step-back error naming a row | trades are not clock-ordered within a group | sort by clock per group, or pass `on_step_back="skip"` to drop late trades (which can even differ when resuming from a saved state) |
| mid-stream bar with `complete=False` | a `session`, `gap_cap`, or `max_span` boundary closed the open bar early | read `time_known` for when that bar actually finalized, or pass `partial="drop"` |
| downstream join leaks future bar data | bar joined on `time_open` instead of when the bar closed | join or merge downstream on `time_known`, never `time_open` |
| state-load mismatch error | resumed call changed bar settings or aggregate definitions | pass identical settings and aggregates (only `on_step_back` may change on resume) |

For synchronized refresh-time sampling across asynchronous series instead of activity-driven bars, switch to `rp.stream.refresh_time` in [Align series that tick at their own times](align-series-that-tick-at-their-own-times.md), or use `rp.stream.merge` in [Merge streams by the clock](merge-streams-by-the-clock.md) to keep every raw tick interleaved in clock order.

## Next steps

Extend this workflow with these related guides and references:

- [Make features that look back over the stream](make-window-features.md) — compute rolling features on bar streams or sign trades with `rp.ops.tick_sign`.
- [Merge streams by the clock](merge-streams-by-the-clock.md) — interleave multiple raw streams before aggregating into bars.
- [Checkpoint a pipeline of stages](checkpoint-a-pipeline-of-stages.md) — save `bars` state atomically alongside downstream windows and model banks.
- [`rp.stream.bars`](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.bars) and [`rp.ops.tick_sign`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.tick_sign) API references — full parameter signatures, carry rules, and state persistence details.
