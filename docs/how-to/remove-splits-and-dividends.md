<!-- kind: how-to -->
# Remove splits and dividends from a price series

This how-to is for anyone who reads a long mean or window of a stock's
raw price and finds a split or an ex-dividend drop in it, where the
market made no move. It builds each symbol's adjustment factor and a
total-return index as columns in the
[query](../GLOSSARY.md#the-model-bank-and-what-it-reads) before the
[model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads), runs the
window operators on the index, which has no mechanical jumps, and reads
the level back in today's price units. It ends with the two numbers a
stream fed in chunks carries from one chunk to the next.

## Prerequisites

These steps need the library, and a price series with its corporate
actions:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- One row for each symbol and trading day, with the closing `price`, a
  `split_ratio` and a `dividend`. The `split_ratio` is new shares per old
  share: 2.0 on the day a 2-for-1 split takes effect, otherwise 1.0. The
  `dividend` is the cash paid on a share held before the ex-date, on that
  ex-date, otherwise 0.0. Take both from a feed of corporate actions, not
  from the prices: a drop in a price says nothing about whether it was a
  split.
- A [clock](../GLOSSARY.md#time) column, here `day`, a trading-day
  counter. [Choose the clock](#choose-the-clock) says why a counter and
  not a date.

## Build the factor and the index before the bank

A holder of one share at yesterday's close holds `split_ratio` shares at
today's close, each worth today's price, and has `dividend` in cash if
today is an ex-date. The holder's gain over the day is the
**forward factor**:

`f_t = (P_t * s_t + D_t) / P_(t-1)`

where `P` is the price, `s` the split ratio and `D` the dividend. On a day
with no event `s` is 1 and `D` is 0, so `f_t` is the plain price ratio
`P_t / P_(t-1)`. On a 2-for-1 split day the price halves and `f_t` stays
near 1; on an ex-date the price falls by about `D` and `D` is added back.
The **total-return index** multiplies the factors together, from 1 on the
symbol's first day:

`I_t = I_(t-1) * f_t`

The index follows the price on every day with no event, and carries the
holder's gain across the events, so a mean of it sees no jump at them.

1. **Sort the query by symbol and clock.** The factor and the index read
   each symbol's rows in order.
2. **Make the factor with Polars' `shift(1).over("symbol")`,** the
   symbol's own yesterday's price, and give the first row of each symbol a
   factor of 1 with `fill_null(1.0)`.
3. **Make the index with `cum_prod().over("symbol")`.**
4. **Sort back to clock order across the symbols,** with
   `maintain_order=True`. `.rheon.with_windows` reads the rows in clock
   order across all groups, as one stream ([Make features that look back
   over the stream](make-window-features.md) has the rule).
5. **Call `.rheon.with_windows` with the mean of the index,** and
   `group="symbol"` for a window of each symbol's own.

Both `shift` and `cum_prod` read other rows than the row's own, so they
belong in the query, before the bank. rheon refuses them inside a window
formula, naming the node. A formula is computed a chunk at a time, and
there a `shift` or a cumulative function would read only its chunk's
rows, so its value would depend on where a chunk ended. The last lines of
the recipe show the refusal.

This code builds 60 trading days of two symbols, AAA with a 2-for-1 split
on day 30 and BBB with a dividend of 2.00 on day 45, and saves them to
`prices.parquet`. It makes the index, takes a 10-day half-life mean of
the raw price and of the index, and prints the day each event happens:

```python
import re

import numpy as np
import polars as pl
from rheon import polars as rp

# Two symbols over 60 trading days: AAA splits 2-for-1 on day 30, BBB pays 2.00 on day 45.
rng = np.random.default_rng(7)
frames = []
for symbol, start, split_on, dividend_on in [("AAA", 100.0, 30, -1), ("BBB", 40.0, -1, 45)]:
    day = np.arange(60)
    split = np.where(day == split_on, 2.0, 1.0)                  # new shares per old share
    dividend = np.where(day == dividend_on, 2.0, 0.0)            # cash per share held, on its ex-date
    # The day's total return, then the price it leaves once the event has taken its part.
    growth = np.exp(rng.normal(0.0004, 0.01, 60))
    growth[0] = 1.0
    price = np.empty(60)
    price[0] = start
    for t in range(1, 60):
        price[t] = (price[t - 1] * growth[t] - dividend[t]) / split[t]   # the split divides the price, the dividend takes cash off it
    frames.append(pl.DataFrame({"symbol": symbol, "day": day, "price": price.round(4),
                                "split_ratio": split, "dividend": dividend}))
pl.concat(frames).write_parquet("prices.parquet")

# 1 to 3. The factor and the index, from each symbol's own rows.
yesterday = pl.col("price").shift(1).over("symbol")                      # null on a symbol's first row
with_index = (
    pl.scan_parquet("prices.parquet")
    .sort("symbol", "day")                                               # 1
    .with_columns(factor=((pl.col("price") * pl.col("split_ratio") + pl.col("dividend")) / yesterday).fill_null(1.0))   # 2
    .with_columns(index=pl.col("factor").cum_prod().over("symbol"))      # 3
)

# 4 and 5. Back in clock order across the symbols, the two means, a half-life of 10 trading days.
means = (
    with_index.sort("day", "symbol", maintain_order=True)                # 4
    .rheon.with_windows(                                                 # 5
        raw_mean=rp.ops.ewm_mean("price", half_life=10),                 # the mean of the raw price, for contrast
        index_mean=rp.ops.ewm_mean("index", half_life=10),               # the mean of the index
        clock="day", gap_cap=5, group="symbol",
    )
    .collect()
)

# The day of each event: the price against the two means.
def row(symbol, day):
    return means.filter((pl.col("symbol") == symbol) & (pl.col("day") == day)).row(0, named=True)

for symbol, day in [("AAA", 30), ("BBB", 45)]:
    before, now = row(symbol, day - 1), row(symbol, day)
    print(f"{symbol}, day {day}: price {now['price'] / before['price'] - 1:+.1%}, "
          f"mean of the raw price {now['raw_mean'] / before['raw_mean'] - 1:+.1%}, "
          f"mean of the index {now['index_mean'] / before['index_mean'] - 1:+.1%}")

# A shift inside a formula is refused, by name.
try:
    rp.ops.ewm_mean(pl.col("price").shift(1), half_life=10)
except ValueError as e:
    print("refused:", re.search(r"holds the method \w+", str(e)).group())
```

```text
AAA, day 30: price -50.7%, mean of the raw price -3.6%, mean of the index -0.5%
BBB, day 45: price -5.7%, mean of the raw price -0.4%, mean of the index -0.1%
refused: holds the method shift
```

On the split day the price falls by half, and the mean of the raw price
falls 3.6% on it, a step the market never made, and then keeps
falling toward the new price for several half-lives. The mean of the index
moves by half a percent on the day, as a mean of a series of the market's
own moves does. On BBB's ex-date the raw price falls 5.7%, which is mostly
the dividend, and the index falls by an ordinary day's move.

## Read the level in today's price units

**To read the mean back as a price, multiply it by `P_t / I_t`.** The
index is in its own units, 1 on the first day, and `P_t / I_t` converts
it to today's: `level_t = E_t * P_t / I_t`, where `E_t` is the mean of the
index. Added as a column after the means:

```python
with_level = means.with_columns(level=pl.col("index_mean") * pl.col("price") / pl.col("index"))
```

This is the mean of the symbol's earlier prices, each restated in today's
shares and with the dividends as a gain. The mean is a weighted sum of the
index values, `E_t = sum(w_i * I_i)`, and `I_i * P_t / I_t` is what the
earlier price `P_i` would have been had it been quoted in today's units.
Dividing by `I_t` and multiplying by `P_t` rescales every term at once.

The same level comes from **rescaling the mean by each event's factor** as
it happens. Between day `t-1` and day `t`, an earlier price restated in
today's units is its old restatement times `(P_t / P_(t-1)) / f_t`. That
is 1 on a day with no event, so the mean moves only by the new row, and on
a split day with no dividend it is `1 / s_t`: the mean in the old shares
is divided by the split ratio. With a dividend and no split the scale is
`P_t / (P_t + D_t)`, a little under 1, which lowers the earlier prices by
the dividend's share of the price. [Check the
result](#check-the-result) does this rescaling by hand, and gets the level.

Because the level is in today's units, it falls with the price at a split:
on day 30 AAA's level is near 47 beside its price of 44, where the raw
mean is near 92. **Read a feature that does not depend on the units, such as the price
over its level,** and it has no jump at the split:

```python
# The price over its mean on the day before the event and on it, raw and adjusted.
adjusted = with_level.with_columns(raw_ratio=pl.col("price") / pl.col("raw_mean"),
                                   adjusted_ratio=pl.col("price") / pl.col("level"))
for symbol, day in [("AAA", 30), ("BBB", 45)]:
    before = adjusted.filter((pl.col("symbol") == symbol) & (pl.col("day") == day - 1)).row(0, named=True)
    now = adjusted.filter((pl.col("symbol") == symbol) & (pl.col("day") == day)).row(0, named=True)
    print(f"{symbol}, day {day}: price over its mean, raw {before['raw_ratio']:.3f} -> {now['raw_ratio']:.3f}, "
          f"adjusted {before['adjusted_ratio']:.3f} -> {now['adjusted_ratio']:.3f}")
```

```text
AAA, day 30: price over its mean, raw 0.944 -> 0.482, adjusted 0.944 -> 0.934
BBB, day 45: price over its mean, raw 0.990 -> 0.937, adjusted 0.990 -> 0.985
```

## Leave the dividend's gain out

The total-return index counts a dividend as a gain, as a holder who
reinvested it would see. To remove the ex-date drop without counting the
dividend as a gain, use the step from yesterday's price less the
dividend, the price the share has once it has gone ex:

`f_t = P_t * s_t / (P_(t-1) - D_t)`

This is the plain split-adjusted ratio `P_t * s_t / P_(t-1)` divided by
`c_t = (P_(t-1) - D_t) / P_(t-1)`, the share of yesterday's price that
stays after the dividend. Back-adjusting a price series for a dividend
multiplies every earlier price by `c_t`, which leaves yesterday at
`P_(t-1) - D_t`, and the next step is `P_t * s_t` against that. On an
ex-date `P_t` is about `P_(t-1) - D_t`, so the factor is near 1, as the
total-return factor is. **To keep a dividend's drop as a price move,** and
remove splits only, set `D_t` to 0 in the first formula: the factor is
then `P_t * s_t / P_(t-1)`.

The two indexes differ by the dividend's share of the price on the
ex-date and compound from it. This code makes the price-only factor and
prints BBB's three ratios on its ex-date:

```python
# The price-only factor: the step from yesterday's price less the dividend.
price_only = (
    pl.scan_parquet("prices.parquet").sort("symbol", "day")
    .with_columns(price_factor=(pl.col("price") * pl.col("split_ratio") / (yesterday - pl.col("dividend"))).fill_null(1.0))
    .with_columns(price_index=pl.col("price_factor").cum_prod().over("symbol"))
    .collect()
)
joined = price_only.join(means.select("symbol", "day", "factor", "index"), on=["symbol", "day"])
bbb = joined.filter((pl.col("symbol") == "BBB") & (pl.col("day").is_in([44, 45]))).sort("day")
print(f"BBB, day 45: price ratio {bbb['price'][1] / bbb['price'][0]:.4f}, "
      f"total-return factor {bbb['factor'][1]:.4f}, price-only factor {bbb['price_factor'][1]:.4f}")
print(f"BBB's index at day 59: total return {joined.filter(pl.col('symbol') == 'BBB')['index'][-1]:.4f}, "
      f"price only {joined.filter(pl.col('symbol') == 'BBB')['price_index'][-1]:.4f}")
```

```text
BBB, day 45: price ratio 0.9428, total-return factor 0.9942, price-only factor 0.9939
BBB's index at day 59: total return 0.9719, price only 0.9716
```

## Why not a vendor's back-adjusted close

A vendor's adjusted close is back-adjusted: when an event happens, every
earlier price is multiplied by its factor, so the series ends in today's
shares. Two things follow, and each is a flaw for a backtest:

- **Its value on day `t` depends on the events after `t`.** The adjusted
  close on day 10 is the raw close times the factors of every event up to
  the latest download. A feature built from it on day 10 has read splits
  that had not happened, which looks ahead. The forward index at `t` is
  made from the rows up to `t`, and only from them.
- **Its history changes between downloads.** A new split rewrites every
  earlier price, so a mean, a [saved
  state](../GLOSSARY.md#saving-and-serving) or a feature column made from
  an earlier download no longer matches the next one. A new event adds a
  factor only to the forward index's later values, and leaves the earlier
  ones as they were.

## Feed it a stream in chunks

**When the stream arrives in chunks, carry each symbol's last price and
last index from one chunk to the next.** `shift` and `cum_prod` start over at
the start of each chunk: a symbol's first row has no yesterday, so its
factor is 1, and its index starts again at 1. A split on the first day of
a chunk would then go unseen, and the level's `P_t / I_t` would no longer
match the earlier chunks' units. So keep the two numbers with the bank's
state, saved and loaded together (a [window
run's](resume-a-window-run.md) `save_state` and `load_state` carry the
windows' part).

1. **After each chunk, take each symbol's last `price` and last `index`.**
   Write them to a parquet file beside the bank's saved state.
2. **Before the next chunk, join them on `symbol`.** Fill a missing
   `last_price` from `shift(1)`'s null first row, so the first row's factor
   is a real one, and multiply `cum_prod()` by the carried index.
3. **Sort after the join.** A join does not promise its rows' order, and
   `shift` and `cum_prod` read it.

This code makes the index of `prices.parquet` in two chunks, days 0 to
29 and days 30 to 59, and compares it with the index of one run over the
whole file:

```python
def adjust(chunk, carried):
    """The factor and the index of a chunk, from the last price and last index of the chunk before."""
    start = carried if carried is not None else pl.LazyFrame(      # the first chunk carries nothing
        schema={"symbol": pl.String, "last_price": pl.Float64, "last_index": pl.Float64})
    return (
        chunk.join(start, on="symbol", how="left")                                         # 2
        .sort("symbol", "day")                                                             # 3
        .with_columns(last_index=pl.col("last_index").fill_null(1.0),
                      before=pl.col("price").shift(1).over("symbol").fill_null(pl.col("last_price")))
        .with_columns(factor=((pl.col("price") * pl.col("split_ratio") + pl.col("dividend")) / pl.col("before")).fill_null(1.0))
        .with_columns(index=pl.col("last_index") * pl.col("factor").cum_prod().over("symbol"))
        .drop("last_price", "last_index", "before")
    )

prices = pl.scan_parquet("prices.parquet")
whole = adjust(prices, None).collect()                                 # one run over every day

# 1. After the first chunk, each symbol's last price and last index.
first = adjust(prices.filter(pl.col("day") < 30), None).collect()
carry = first.group_by("symbol").agg(last_price=pl.col("price").last(), last_index=pl.col("index").last())
carry.write_parquet("carry.parquet")                                   # beside the bank's saved state

# 2 and 3. The second chunk starts from them.
second = adjust(prices.filter(pl.col("day") >= 30), pl.scan_parquet("carry.parquet")).collect()
split = pl.concat([first, second]).sort("symbol", "day")
print(f"two chunks: {first.height} rows, then {second.height}; largest gap from one run's index "
      f"{(split['index'] - whole['index']).abs().max():.1e}")
```

```text
two chunks: 60 rows, then 60; largest gap from one run's index 5.6e-16
```

The two chunks' index equals one run's to the last digits of a product
taken in a different order, so the level and the means built on it are the
same.

## Choose the clock

**For a window of N trading days, make the clock a trading-day counter and
give `half_life` or `window_size` in days.** One step of the counter is
one trading day, so a weekend or a holiday takes nothing from a window,
as it takes nothing from the market. Number the days over the exchange's
calendar, such as `pl.col("date").rank("dense") - 1` over all the dates of
the feed. In a stream, take the counter from the calendar, so it goes on
from chunk to chunk, and not from the chunk's own rows.
`gap_cap` is then a number of trading days, and a symbol that goes quiet
for longer than it, such as a halted one, starts its windows over.

**For a window of calendar time,** use the date or datetime as the clock,
with durations such as `half_life="14d"`. A weekend then weighs as two
days of the half-life, and a mean over "the last 30 days" holds about 21
trading days, a few more across a holiday. Pick this when the quantity is
about elapsed time, such as interest or a news half-life, and the counter
when it is about days the market traded.

## Check the result

**Rescale the mean by hand, from the factors, and compare it with the
level.** The column `level` is `index_mean * price / index`. A mean that
is rescaled by `(P_t / P_(t-1)) / f_t` before the new price joins it must
give the same numbers. rheon's `ewm_mean` weights as Polars'
`ewm_mean_by` does. The new mean is the old one times
`0.5 ** (step / half_life)`, plus the new value times the rest. This code
does that on AAA:

```python
# The level by hand: rescale the mean to the day's units, decay it, add the day's price.
decay = 0.5 ** (1 / 10)                                    # a step of one day, a half-life of 10
aaa = with_level.filter(pl.col("symbol") == "AAA")
by_hand = [aaa["price"][0]]
for t in range(1, aaa.height):
    rescale = (aaa["price"][t] / aaa["price"][t - 1]) / aaa["factor"][t]    # 1 on a day with no event, 1/2 on the split
    by_hand.append(decay * by_hand[-1] * rescale + (1 - decay) * aaa["price"][t])
print(f"largest gap between the level and the rescaled mean: {(aaa['level'] - pl.Series(by_hand)).abs().max():.1e}")

# A day with no split or dividend: the factor is the price ratio.
ratios = aaa.with_columns(ratio=pl.col("price") / pl.col("price").shift(1)).filter(
    pl.col("split_ratio") == 1.0, pl.col("dividend") == 0.0, pl.col("day") > 0)
print(f"largest gap between factor and price ratio on a day with no event: {(ratios['factor'] - ratios['ratio']).abs().max():.1e}")
```

```text
largest gap between the level and the rescaled mean: 5.7e-14
largest gap between factor and price ratio on a day with no event: 0.0e+00
```

| what you see | what it means | what to do |
|---|---|---|
| the price over its mean falls by about the split ratio on a split day | the mean is of the raw price | take the mean of `index` and read it back as the level |
| a factor far from 1 on a day with no event in the feed | a split or a dividend is missing from the corporate-actions feed | add the event; a factor near 2 or 0.5 is a missed split |
| a factor far from 1 on an ex-date with a dividend | `dividend` is per share after a split, or in other units than `price` | give `dividend` per share held before the ex-date, in the price's units |
| an index that returns to 1 at the start of each chunk | the chunk did not carry the last index | join the carried `last_index` and `last_price`, as the chunk recipe does |
| a refusal naming `shift` or `cum_prod` | one is inside a window formula | make it a column in the query first, then name the column in the operator |
| rows of a symbol not in clock order | a join or a shuffle ran after the sort | sort by symbol and clock again just before `shift` and `cum_prod` |
