<!-- kind: how-to -->
# Watch a feed's timing

This how-to is for anyone who reads a live feed, such as quotes from an
exchange, and wants to know when it falls behind, slows down or freezes
before a model learns from stale rows. It makes four columns with the
operators of `rp.ops`: how late rows arrive (`clock_lag`), how fast that
lag grows (`clock_drift`), how often rows come (`clock_step`), and how long
a value has held (`run_length`). It then flags the rows where one passes a
threshold.

## Prerequisites

These steps need the library and a feed with two times:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- Each row's arrival time, which is the stream's
  [clock](../GLOSSARY.md#time), and, for the lag, the time of its event,
  such as the exchange's stamp. Both are temporal, or both are numbers in
  one unit.
- [Make features that look back over the
  stream](make-window-features.md), which shows how `.rheon.with_windows`
  computes the operators as columns.

## Make the timing columns

Each operator keeps decayed sums for each group, so its column reads the
recent rows, weighted by their age on the stream's clock. A row's weight
halves every `half_life`.

1. **Compute `rp.ops.clock_lag(arrival, event, half_life=...)`** for the
   decayed mean lag of arrival behind event, in seconds.
2. **Compute `rp.ops.clock_drift(arrival, event, half_life=...)`** for the
   decayed slope of that lag on the arrival time: 0.002 is a lag that grows
   2 milliseconds a second. It tells a feed late by a steady amount from
   one that falls further behind.
3. **Compute `rp.ops.clock_step(arrival, half_life=...)`** for the mean
   step between rows. `stat="std"` gives how regular the steps are, and
   `stat="zeros"` or `stat="backs"` how often a stamp repeats or goes back.
4. **Compute `rp.ops.run_length(value)`** for how many rows in a row the
   value has not changed. It is 1 on a row whose value moved.
5. **Pass them to `.rheon.with_windows` with `clock` set to the arrival
   time,** and a `gap_cap`, past which the decayed sums start again.

This code builds a feed of 4,000 quotes that falls behind for a while,
then freezes on one price for 300 rows, then slows to a row every 5
seconds:

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl
from rheon import polars as rp

# 4,000 quotes, a second apart, with a lag of about 0.06 s behind their event.
rng = np.random.default_rng(20)
n = 4_000
row = np.arange(n)
arrival = np.cumsum(np.where((row >= 3_000) & (row < 3_400), 5.0, 1.0))   # rows 3,000 to 3,399: 5 s apart
lag = 0.05 + rng.exponential(0.01, n)
lag += np.where((row >= 1_000) & (row < 2_000), 0.002 * (arrival - arrival[1_000]), 0.0)   # falls behind
# A price that walks, frozen on rows 2,200 to 2,499, and the frame saved.
price = np.round(100 + np.cumsum(rng.normal(0, 0.02, n)), 2)
price[2_200:2_500] = price[2_199]                                           # frozen
start = datetime(2024, 5, 2, 9, 30)
pl.DataFrame({
    "arrived": [start + timedelta(seconds=float(a)) for a in arrival],
    "event": [start + timedelta(seconds=float(a - l)) for a, l in zip(arrival, lag)],
    "price": price,
}).write_parquet("feed.parquet")

# 1 to 5. The feed's timing, each weighted by the last minute.
watch = pl.scan_parquet("feed.parquet").rheon.with_windows(
    lag=rp.ops.clock_lag("arrived", "event", half_life="1m"),
    drift=rp.ops.clock_drift("arrived", "event", half_life="1m"),
    step=rp.ops.clock_step("arrived", half_life="1m"),
    held=rp.ops.run_length("price"),
    clock="arrived", gap_cap="1m",
).collect()
for i in (900, 1_900, 2_450, 3_300):
    r = watch.row(i, named=True)
    print(f"row {i}, {r['arrived'].time()}: lag {r['lag']:.3f} s, drift {r['drift'] * 1000:.2f} ms/s, "
          f"step {r['step']:.2f} s, held {r['held']:.0f} rows")
```

```text
row 900, 09:45:01: lag 0.061 s, drift 0.01 ms/s, step 1.00 s, held 1 rows
row 1900, 10:01:41: lag 1.688 s, drift 1.99 ms/s, step 1.00 s, held 2 rows
row 2450, 10:10:51: lag 0.070 s, drift -0.59 ms/s, step 1.00 s, held 252 rows
row 3300, 10:45:05: lag 0.057 s, drift -0.00 ms/s, step 5.00 s, held 1 rows
```

At row 1,900 the feed is 1.7 seconds behind and falling further behind by
2 milliseconds a second, as planted. At row 2,450 the price has not moved
for 252 rows. At row 3,300 rows come every 5 seconds.

## Flag the rows to hold back

A flag is a condition on the timing columns, written in Polars. A model
can then skip the flagged rows, or weigh them less.

1. **Write each threshold as a Polars condition on its column,** such as
   `pl.col("lag") > 0.5` or `pl.col("held") >= 60`.
2. **Combine them in a `flag` column,** and filter or weight the rows a
   model learns from with it.
3. **Choose each threshold from the column's values on a stretch you know
   was healthy,** such as its largest value there.

This code flags the rows of the feed and prints where each condition first
holds:

```python
# 1 and 2. A row is flagged where the feed is late, frozen or slow.
checks = {
    "late": pl.col("lag") > 0.5,
    "frozen": pl.col("held") >= 60,
    "slow": pl.col("step") > 2.0,
}
flagged = watch.with_columns(**checks).with_columns(flag=pl.any_horizontal(*checks))
for name in checks:
    first = flagged.filter(pl.col(name)).row(0, named=True)
    print(f"{name}: first at {first['arrived'].time()}, {flagged[name].sum()} rows")
print(f"flagged: {flagged['flag'].sum()} of {flagged.height} rows")
```

```text
late: first at 09:51:45, 819 rows
frozen: first at 10:07:39, 242 rows
slow: first at 10:21:25, 425 rows
flagged: 1486 of 4000 rows
```

The feed starts to fall behind at 09:46:40, and its lag passes 0.5 seconds
about 5 minutes later. A frozen price is flagged at its 60th row. The
steps lengthen at 10:20:00, and the decayed mean step passes 2 seconds 17
rows later.

## Check the result

**Print the columns on a stretch you know was healthy, and on one you
know was not**, as the first example does. A healthy stretch shows a small
steady lag, a drift near 0 and short runs.

| what you see | what it means | what to do |
|---|---|---|
| a lag that is large and steady, with a drift near 0 | the feed is late by a fixed amount, such as a network delay | set the lag's threshold above that delay, if the model can use rows that late |
| a drift above 0 that stays | the consumer is slower than the feed, or two clocks drift apart | read the feed faster, or correct the event clock |
| `run_length` high on a value that does not move often | the value is legitimately quiet, such as the price of an illiquid stock | set its threshold from a quiet stretch of that stock |
| the drift null on the first rows | a slope needs two arrival times | leave those rows unflagged |
| an error that `half_life` is not given | the timing operators have no default decay | give a `half_life`, or `float("inf")` to weigh every row the same |
| the lag, drift and step start again after a quiet spell | a gap past `gap_cap` starts their decayed sums over | give a longer `gap_cap` |

[A stream's health: run lengths and two
clocks](../WINDOWS.md#a-streams-health-run-lengths-and-two-clocks)
explains the operators, and every parameter is in the docstrings of
[`clock_lag`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.clock_lag),
[`clock_drift`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.clock_drift),
[`clock_step`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.clock_step)
and
[`run_length`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.run_length).
