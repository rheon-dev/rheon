<!-- kind: how-to -->
# Aggregate ticks into bars

This how-to is for anyone with a stream of trades who wants bars: one row
for each run of trades whose count, volume or value reaches a threshold,
in place of one row a minute. It makes volume and dollar bars with
`rp.stream.bars`, imbalance bars from the signed volume `rp.ops.tick_sign`
gives, and bars over a stream that arrives a file at a time.

## Prerequisites

These steps need the library and a stream of trades:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- Trades with a [clock](../GLOSSARY.md#time) column, a price and a size,
  in clock order within each group, such as each symbol.
- For imbalance bars, [Make features that look back over the
  stream](make-window-features.md), which shows how `.rheon.with_windows`
  computes an operator as a column.

## Make volume and dollar bars

A volume bar closes at the trade that brings the running volume to the
next multiple of the threshold. The part past it is carried into the next
bar, so the bars close at the multiples of the running total. A trade larger than the threshold
stays whole in one bar.

1. **Call `rp.stream.bars` with the stream, its `clock`, `kind="sum"`, a
   `threshold` and the `quantity` to sum,** such as `quantity="size"` for
   volume bars. `quantity=pl.col("price") * pl.col("size")` makes dollar
   bars, and `kind="count"` makes tick bars of `threshold` trades.
2. **Name each column of a bar as a keyword, with its Polars
   aggregation** over the bar's trades, such as `close=pl.col("price").last()`
   or `trades=pl.len()`.
3. **Give `group` the symbol column when the stream holds several,** so
   each symbol has bars of its own.
4. **Give `final=True` when the input is the whole stream,** so the bar
   still open at its end comes out, with `complete` false. Leave it out
   when more trades will follow.

This code builds 6,000 trades of one stock, a few seconds apart, and makes
a bar each time 50,000 shares have traded:

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl
from rheon import polars as rp

# 6,000 trades on 2 May 2024: a price on a cent grid and a size in round lots.
rng = np.random.default_rng(19)
n = 6_000
seconds = np.cumsum(rng.integers(1, 10, n))
ts = [datetime(2024, 5, 2, 9, 30) + timedelta(seconds=int(s)) for s in seconds]
price = np.round(50 + np.cumsum(rng.choice([-0.01, 0.0, 0.01], n, p=[0.3, 0.4, 0.3])), 2)
size = rng.integers(1, 20, n) * 100
pl.DataFrame({"ts": ts, "price": price, "size": size}).write_parquet("trades.parquet")

# 1, 2 and 4. A bar each time 50,000 shares have traded.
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

The first bar's last trade takes the volume to 50,400, so 400 shares are
carried into the second bar. Its 50,500 shares take the running total to
100,900, past the second multiple, and it carries 900.

## Make imbalance bars from the tick rule

An imbalance bar closes once the signed volume within it reaches the
threshold either way: once buyers or sellers have dominated by that much.
A feed with no trade side signs each trade by the tick rule. A trade above
the last price is a buy (+1) and one below is a sell (−1). A trade at the
same price takes the sign of the trade before it.

1. **Make the signed volume a column with `.rheon.with_windows`,** as
   `rp.ops.tick_sign("price") * pl.col("size")`. A bar does not compute a
   window operator itself, so it reads the column.
2. **Call `rp.stream.bars` on that query with `kind="imbalance"` and the
   column as `quantity`.**
3. **Read the column's sum in each bar** to see which side closed it.

This code makes imbalance bars of 20,000 shares from the same trades:

```python
# 1. Each trade's size, signed by the tick rule.
signed = pl.scan_parquet("trades.parquet").rheon.with_windows(
    signed=rp.ops.tick_sign("price") * pl.col("size"), clock="ts", gap_cap="10m",
)
# 2 and 3. A bar each time the signed volume within it reaches 20,000 either way.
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

The first trade has no sign, since it has no price before it, and its size
counts for nothing. A bar takes 51 trades where one side dominates, and
281 where buys and sells balance.

## Make bars over a stream that arrives in parts

The bar still open at the end of one part goes on in the next, so bars
made a file at a time are the bars of one run.

1. **Give each part's run but the last `save_state=` a file name.** The
   open bar is kept in the state, and does not come out.
2. **Give the next part's run `load_state=` the same file.**
3. **Give `final=True` only to the part that ends the stream.**

This code cuts the trades into two files and compares the bars with the
volume bars above:

```python
# The same trades as two files.
trades = pl.read_parquet("trades.parquet")
trades.head(3_500).write_parquet("part1.parquet")
trades.slice(3_500).write_parquet("part2.parquet")

volume = dict(clock="ts", kind="sum", threshold=50_000, quantity="size", **ohlc)
first = rp.stream.bars(pl.scan_parquet("part1.parquet"), **volume, save_state="bars.state").collect()   # 1.
rest = rp.stream.bars(pl.scan_parquet("part2.parquet"), **volume, load_state="bars.state", final=True).collect()  # 2. and 3.
print(f"{first.height} bars, then {rest.height}; one run's bars: {pl.concat([first, rest]).equals(volume_bars)}")
```

```text
70 bars, then 51; one run's bars: True
```

## Check the result

**Read `volume` (or the aggregate of the quantity) and `carry` of the
first bars**, as the first example prints: each complete bar's running
total ends at a multiple of the threshold.

| what you see | what it means | what to do |
|---|---|---|
| an error that a window operator is in `quantity` | a bar does not compute `tick_sign` or another operator | make it a column with `.rheon.with_windows` first, and pass the column's name |
| fewer bars than expected, the last trades missing | the open bar at the end waits for more trades | give `final=True` on the run that ends the stream |
| an error naming a row whose clock steps back | the trades of a group are not in clock order | sort by the clock within each group; give `on_step_back="skip"` to drop a late trade |
| a bar with `complete` false in the middle of a stream | a `session`, `gap_cap` or `max_span` cut it short | read `time_known` for when it became known, or give `partial="drop"` |
| bars that look ahead of a stream they are joined with | a bar is known only at the trade that closed it | join or merge on `time_known`, not on `time_open` |
| an error that `load_state` was saved by another call | the resumed call's settings or aggregates differ | give the same settings and aggregates as the run that saved it |

A statistic over the last 50 bars is a window of 50 rows over the bars,
which a bank or `.rheon.with_windows` reads as any other stream. Every
parameter is in the docstrings of
[`bars`](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.bars)
and
[`tick_sign`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.tick_sign).
