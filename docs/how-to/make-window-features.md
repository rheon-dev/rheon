<!-- kind: how-to -->
# Make features that look back over the stream

This how-to is for anyone who wants a model to read a feature computed
from the rows before each row, such as the last minute's time-weighted
mid. It makes the feature a column in the
[query](../GLOSSARY.md#the-model-bank-and-what-it-reads) (a chain of
Polars steps that runs only when you ask for its result) before the
[model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads), with the
window operators of `rp.ops` and `.rheon.with_windows`.

## Prerequisites

These steps need the library, a stream with a clock, and rows in clock
order:

- rheon installed with Polars, and
  [Example data](../EXAMPLE-DATA.md) built. The examples read
  `trades`, a stream of quotes with trades between them, saved as
  `trades.parquet`. Its `mid` is on every row, and `side`, `quantity` and
  `price` are null on a quote.
- A [clock](../GLOSSARY.md#time) column, here the timestamp column `ts`.
  The operators measure their windows on it. A clock requires a
  [`gap_cap`](../GLOSSARY.md#time), the largest clock step a window
  measures: a longer step, such as a weekend, ends every window open
  across it.
- The rows in clock order across all
  [groups](../GLOSSARY.md#the-model-bank-and-what-it-reads), as one
  stream. [Put rows in clock order](put-rows-in-clock-order.md) shows how.

## Add the features as columns before the bank

A [window operator](../GLOSSARY.md#fitting-a-model) of
[`rp.ops`](https://rheon-dev.github.io/rheon/ops.html), such as
`rp.ops.ewm_mean`, returns a Polars expression (a column computation, such as
`pl.col("x") + 1`). Its value on each row is computed over the rows near
it on the clock. By default the window looks back from the row, so it
makes a feature. Each operator keeps running sums, so it does the same
work on a row however long its window, where Polars' `rolling` gathers the
window's rows again for every row. [What a window operator
costs](../PERFORMANCE.md#what-a-window-operator-costs) has the timings.
[How a window operator weighs the rows near each row](../WINDOWS.md)
lists every operator, and how each one weighs the rows of its window.

1. **Write each feature as a formula around a window operator.** Give it
   a `half_life`, how fast the weights fall away from the row, and, to cut
   the window off, a `window_size`, how far back it reaches. Both are in the clock's
   units: numbers on a numeric clock, and durations such as `"10s"` on a
   temporal one. Around the operators, write element-wise Polars:
   `pl.col("mid") - rp.ops.ewm_mean("mid", half_life="5s", window_size="2m")`
   is the mid against its recent mean. [What a formula may
   hold](../WINDOWS.md#why-a-formula-around-the-operators-is-element-wise)
   lists what a formula may hold.
2. **Call `.rheon.with_windows` on the query, with each formula as a
   keyword argument.** It adds one column per formula after the input's
   columns, named by its keyword or its `.alias()`. The call is
   [`rp.stream.with_windows(frame, name=formula, ...)`](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.with_windows),
   written in a chain as `lf.rheon.with_windows(...)` on a query or
   `df.rheon.with_windows(...)` on a `DataFrame`.
3. **Give the same call the clock keywords, once for every formula in
   it:** `clock`, its `gap_cap`, and `group` for one set of windows per
   group.
4. **Make the target column with Polars' `with_columns`, chained after
   `with_windows`,** if the input does not hold it.
5. **Chain `.rheon.fit_predict` after it, with a spec that names the new
   columns in its `features`.** Give the
   [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) the same clock
   keywords, so the windows and the model share one clock.
6. **Run the query.** Each row of the output has the input's columns, the
   features, and the spec's
   [output column](../GLOSSARY.md#what-a-bank-writes).

This code makes two trends of the mid, over 5 and 30 seconds, and fits
how far from the mid each trade printed on them. It uses `trades.parquet`
from [Example data](../EXAMPLE-DATA.md):

```python
# Features that look back, on one clock shared with the model.
clock = dict(clock="ts", gap_cap="5m", group="symbol")             # one clock for the windows and the model
trends = pl.scan_parquet("trades.parquet").rheon.with_windows(    # 1 to 3: the features, windows that look back
    trend_5s=pl.col("mid") - rp.ops.ewm_mean("mid", half_life="5s", window_size="2m"),
    trend_30s=pl.col("mid") - rp.ops.ewm_mean("mid", half_life="30s", window_size="2m"),
    **clock,
)
# 5. A model that reads them: the target, how far from the mid each trade printed, null on a quote.
by_trend = rp.spec.ewridge("by_trend", targets=["edge"], features=["trend_5s", "trend_30s"], half_life="30m", **clock)
fitted = (trends.with_columns(edge=(pl.col("price") - pl.col("mid")).abs())  # 4. the target column
                .rheon.fit_predict([by_trend])
                .collect())                                         # 6. run the query
print(fitted.columns)
print(f"rows {fitted.height}, of which predicted {fitted['by_trend'].struct.field('pred_edge').count()}")
```

```text
['ts', 'symbol', 'mid', 'side', 'quantity', 'price', 'trend_5s', 'trend_30s', 'edge', 'by_trend']
rows 3000, of which predicted 2984
```

## Check the result

**Compare an operator with the Polars function it is named after, on one
group's rows.** Each operator computes what that function computes. On one
symbol's rows, where no gap cuts a window, the running mean is Polars'
`ewm_mean_by`. An evenly weighted sum over the last minute
(`half_life=float("inf")`) is Polars' `rolling_sum_by` over the same
minute, on a stream where no two rows share a clock value, as here. This code
uses `trades.parquet` from [Example data](../EXAMPLE-DATA.md):

```python
aaa = pl.read_parquet("trades.parquet").filter(pl.col("symbol") == "AAA")   # one symbol's quotes and trades
aaa.write_parquet("aaa.parquet")
# The running mean and the last minute's volume, by the library.
ours = pl.scan_parquet("aaa.parquet").rheon.with_windows(
    mean=rp.ops.ewm_mean("mid", half_life="5s"),                                 # no window_size: every row of the stretch
    volume=rp.ops.ewm_sum("quantity", half_life=float("inf"), window_size="1m"), # evenly weighted: the last minute's volume
    clock="ts", gap_cap="5m",
).collect()
# The same two by Polars' own functions.
polars = aaa.with_columns(
    mean=pl.col("mid").ewm_mean_by("ts", half_life="5s"),
    volume=pl.col("quantity").fill_null(0.0).rolling_sum_by("ts", "1m"),    # a quote adds no volume
)
for name in ["mean", "volume"]:
    print(f"{name}: largest difference from Polars {(ours[name] - polars[name]).abs().max():.12f}")
```

```text
mean: largest difference from Polars 0.000000000000
volume: largest difference from Polars 0.000000000000
```

## Make a weighted mean, such as a VWAP

**For a weighted mean such as a VWAP (volume-weighted average price),
divide one decayed sum by another:** decayed notional (price times
quantity) by decayed volume, to which the quotes add nothing. For one
side's VWAP, put the same `when/then` inside both sums. The recipe makes
a trend and two VWAPs, each over the last minute. It computes one row's
VWAP again by hand, from the trades in the minute up to it, each weighed
by `0.5 ** (age / 10 s)`. Its last step writes the column to a file with
`sink_parquet`, which runs the query and writes the result to a file
without holding it all in memory. A window that looks ahead, under
`reverse=True`, makes the same column over the rows after each row, which
is a target ([Make a target that looks
ahead](make-a-target-that-looks-ahead.md)). This code uses `trades` and
`trades.parquet` from [Example data](../EXAMPLE-DATA.md):

```python
from datetime import timedelta

# A trend and two VWAPs, each looking back over the last minute.
notional = pl.col("price") * pl.col("quantity")
buys = pl.when(pl.col("side") == "buy")
last_minute = dict(half_life="10s", window_size="1m")
windowed = rp.stream.with_windows(
    trades,
    mid_trend=rp.ops.ewm_mean("mid", half_life="5s", window_size="1m") - pl.col("mid"),  # the last minute's time-weighted mid, less the mid now
    vwap=rp.ops.ewm_sum(notional, **last_minute) / rp.ops.ewm_sum("quantity", **last_minute),      # the last minute's trades, weighted most on the latest
    buy_vwap=rp.ops.ewm_sum(buys.then(notional), min_samples=1, **last_minute) / rp.ops.ewm_sum(buys.then("quantity"), min_samples=1, **last_minute),   # the same, buys only; null in a minute with no buy
    clock="ts", gap_cap="5m", group="symbol",
)
print(windowed.columns)

# One row's vwap again by hand, from the trades in its last minute.
row = windowed.row(1000, named=True)
behind = trades.filter(                                        # the trades in (ts - 1m, ts] of the row's symbol
    pl.col("symbol") == row["symbol"], pl.col("price").is_not_null(),
    pl.col("ts") > row["ts"] - timedelta(minutes=1), pl.col("ts") <= row["ts"],
)
weight = 0.5 ** ((row["ts"] - behind["ts"]).dt.total_microseconds() / 1e6 / 10)
by_hand = (weight * behind["price"] * behind["quantity"]).sum() / (weight * behind["quantity"]).sum()
print(f"row 1000: {behind.height} trades in the last minute; vwap {row['vwap']:.6f}, by hand {by_hand:.6f}")

# The same column over the file, written to parquet.
(pl.scan_parquet("trades.parquet")
    .rheon.with_windows(vwap=rp.ops.ewm_sum(notional, **last_minute) / rp.ops.ewm_sum("quantity", **last_minute),
                         clock="ts", gap_cap="5m", group="symbol")
    .sink_parquet("with_windows.parquet"))     # streams, holding about one window of rows
```

```text
['ts', 'symbol', 'mid', 'side', 'quantity', 'price', 'mid_trend', 'vwap', 'buy_vwap']
row 1000: 21 trades in the last minute; vwap 99.529989, by hand 99.529989
```

## Feed the rows in clock order across groups

**Feed `with_windows` the rows in clock order across all groups, as one
stream.** Besides each group's clock, it reads the clock across groups. On
that clock, a [step back](../GLOSSARY.md#time) is refused, naming the row,
unless it is larger than `restart_after_step_back`, which
[resets](../GLOSSARY.md#time) every group's windows. A gap past `gap_cap` on it ends every group's windows. So sort an
input ordered by group with `sort("ts", maintain_order=True)` before the
call. A query whose row order Polars does not guarantee draws an
`OrderNotGuaranteedWarning`. The refusal arrives as the library's
`ValueError` under py-polars 2.0, and as `polars.exceptions.ComputeError`
carrying the same message under 1.x. This code uses `trades` from
[Example data](../EXAMPLE-DATA.md):

```python
import re

# Sorted by symbol, the clock across symbols steps back, and is refused.
by_symbol = trades.sort("symbol")                          # every AAA row, then every BBB row
try:
    rp.stream.with_windows(by_symbol, mid_mean=rp.ops.ewm_mean("mid", half_life="5s"),
                           clock="ts", gap_cap="5m", group="symbol")
except (ValueError, pl.exceptions.ComputeError) as e:
    print(re.search(r'clock column .* at row \d+', str(e)).group())
# Back in clock order, the same call runs.
in_order = by_symbol.sort("ts", maintain_order=True)       # back in clock order across the symbols
print(rp.stream.with_windows(in_order, mid_mean=rp.ops.ewm_mean("mid", half_life="5s"),
                             clock="ts", gap_cap="5m", group="symbol").height)
```

```text
clock column "ts" steps back by 24m45s118ms961us at row 1502
3000
```

## Window an operator's output

Use this when a feature is a window over another window, such as the
recent trend of a rate. An operator's input can be an element-wise formula,
`rp.ops.increment` included, but not another operator, which the outer operator
refuses when it is called.

1. **Make the inner operator a column in one `.rheon.with_windows`
   call.**
2. **Window that column in a second `.rheon.with_windows` call,** chained
   after the first, with the same clock keywords.

Here a rate of traded volume comes from a column of cumulative volume, as
a feed prints it, and a trend of that rate from the second call. Each
symbol trades about 1.56 units a second over the whole stream, and the
rate, read per second, sits near that. This code uses `trades` and
`trades.parquet` from [Example data](../EXAMPLE-DATA.md):

```python
clock = dict(clock="ts", gap_cap="5m", group="symbol")
volume = (
    pl.scan_parquet("trades.parquet")
    .with_columns(cum_volume=pl.col("quantity").cum_sum().over("symbol"))   # a running volume: null on the quotes
    .rheon.with_windows(                                                    # 1. an operator over an increment
        volume_rate=rp.ops.ewm_rate(rp.ops.increment("cum_volume"), half_life="30s", window_size="5m"),   # units traded per second
        **clock,
    )
    .rheon.with_windows(                                                    # 2. a mean of that rate
        rate_trend=rp.ops.ewm_mean("volume_rate", half_life="2m", window_size="10m"),
        **clock,
    )
    .collect()
)
# The stream's own rate, beside each symbol's median rate and trend.
seconds = (trades["ts"].max() - trades["ts"].min()).total_seconds()
print(f"units traded a second by each symbol, over the stream: {trades['quantity'].sum() / seconds / 2:.2f}")
for symbol, rate, trend in volume.group_by("symbol").agg(pl.col("volume_rate", "rate_trend").median()).sort("symbol").iter_rows():
    print(f"{symbol}: volume_rate's median {rate:.2f}, rate_trend's median {trend:.2f}")
```

```text
units traded a second by each symbol, over the stream: 1.56
AAA: volume_rate's median 1.61, rate_trend's median 1.51
BBB: volume_rate's median 1.59, rate_trend's median 1.52
```

## Choose the operator for the feature

`rp.ops` has an operator for each kind of look back, and each runs in the
same `.rheon.with_windows` call as the decayed means above. The exact
rolling, cross-group and seasonal operators keep a state per group that
their `max_state_bytes` bounds.

| the feature | the operator |
|---|---|
| a decayed mean, spread, sum, rate or quantile | `ewm_mean`, `ewm_std`, `ewm_var`, `ewm_sum`, `ewm_rate`, `ewm_quantile` |
| a skew, a kurtosis or an autocorrelation | `ewm_moments` |
| the exact highest, lowest, quantile or rank of the values in a window of the clock, as Polars' `rolling_*_by` gives them | `rolling_max`, `rolling_min`, `rolling_quantile`, `rolling_rank` |
| a row against every group's row at the same clock value, such as a symbol's return against the market's | `cross_mean`, `cross_std`, `cross_quantile`, `cross_rank`, and `cross_ref` for one reference group's value |
| a seasonal profile, such as the typical spread of each hour of the day, read at the row's own hour | `ewm_profile` |
| the trend, season and remainder of a regular series, read a few rows late | `stl`, and `mstl` for several seasons |
| the sine and cosine of the row's phase in a period or a calendar unit, which need no window | `fourier`, `calendar_fourier` |
| how evenly rows arrive, how late they arrive, and how long a value has held | `clock_step`, `clock_lag`, `clock_drift`, `run_length` |
| a trade's side by the tick rule, and a column's step from its last value | `tick_sign`, `increment` |

[How a window operator weighs the rows near each row](../WINDOWS.md) gives
each one's definition and the library it matches. Four of the table's
tasks have a how-to of their own: [Make seasonal
features](make-seasonal-features.md), [Compare each group with the
others](compare-each-group-with-the-others.md), [Watch a feed's
timing](watch-a-feeds-timing.md) and, for `tick_sign`, [Aggregate ticks
into bars](aggregate-ticks-into-bars.md).

1. **Pick the operator from the table, and write it as a formula,** as in
   step 1 of [Add the features as columns before the
   bank](#add-the-features-as-columns-before-the-bank).
2. **Pass it to `.rheon.with_windows` with the clock keywords,** beside
   any other operator.

This code reads four of them on `trades.parquet` from [Example
data](../EXAMPLE-DATA.md): the last minute's highest trade, the last five
minutes' 90% quantile of the mid, each trade's side by the tick rule, and
how often rows arrive:

```python
clock = dict(clock="ts", gap_cap="5m", group="symbol")
more = (
    pl.scan_parquet("trades.parquet")
    .rheon.with_windows(
        high_1m=rp.ops.rolling_max("price", window_size="1m"),                   # the last minute's highest trade
        mid_q90=rp.ops.rolling_quantile("mid", quantile=0.9, window_size="5m"),  # the last five minutes' 90% quantile
        sign=rp.ops.tick_sign("price"),                                          # +1 a buy, -1 a sell, by the tick rule
        step=rp.ops.clock_step("ts", half_life="1m"),                            # the decayed mean step between rows
        **clock,
    )
    .collect()
)
# Each symbol's last row, and its volume signed by the tick rule.
last = more.group_by("symbol").agg(
    pl.col("step", "mid", "mid_q90", "high_1m").last(),
    signed=(pl.col("sign") * pl.col("quantity")).sum(),
)
for r in last.sort("symbol").iter_rows(named=True):
    print(f"{r['symbol']}: a row every {r['step']:.2f} s lately, mid {r['mid']:.2f} against its 90% quantile "
          f"{r['mid_q90']:.2f}, last minute's high {r['high_1m']:.2f}, signed volume {r['signed']:+.0f}")
```

```text
AAA: a row every 1.04 s lately, mid 99.12 against its 90% quantile 99.58, last minute's high 99.22, signed volume -116
BBB: a row every 0.97 s lately, mid 99.09 against its 90% quantile 99.57, last minute's high 99.26, signed volume -102
```

`clock_step` reads in seconds on a temporal clock. A quote row has no
price, so its `sign` is null and adds nothing to the signed volume.

## Solve an equation of the row for a feature

Some features are the root of an equation of the row's columns, such as
an option's implied volatility: the volatility at which a pricing formula
gives the quoted price. `rp.ops.invert` solves it on every row, in Rust,
with no Python call a row. `rp.ops.unknown()` stands for the quantity
solved for, and composes with Polars' operators and `rp.ops.norm_cdf` as
a column does.

1. **Write the equation's left side as a Polars expression of
   `x = rp.ops.unknown()`.**
2. **Call `rp.ops.invert(f, equals, lo, hi, increasing=...)`,** with the
   value to solve for (a column name or a number), a bracket `[lo, hi]`
   that holds the root, and whether `f` rises or falls with `x` over it.
3. **Compute it with `.rheon.with_windows`,** alone or beside other
   operators. A row whose root the bracket does not hold, or whose input
   is missing, gives null; `detail=True` says why in `withheld_reason`.

This code prices three calls at known volatilities, then solves for the
volatilities from the prices:

```python
from math import erf, log, sqrt

def black76_call(f, k, t, vol):                        # an undiscounted call on a forward, by Black's formula
    d1 = (log(f / k) + 0.5 * vol * vol * t) / (vol * sqrt(t))
    n = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    return f * n(d1) - k * n(d1 - vol * sqrt(t))

# Three quotes, each priced at a volatility the code then forgets.
vols = [0.15, 0.25, 0.40]
quotes = pl.DataFrame({"forward": [100.0, 100.0, 100.0], "strike": [90.0, 100.0, 120.0], "years": [0.5, 1.0, 2.0]})
quotes = quotes.with_columns(price=pl.Series([black76_call(f, k, t, v) for (f, k, t), v in zip(quotes.rows(), vols)]))

# The same formula as a Polars expression of the unknown volatility x.
x = rp.ops.unknown()
d1 = ((pl.col("forward") / pl.col("strike")).log() + 0.5 * x * x * pl.col("years")) / (x * pl.col("years").sqrt())
price = pl.col("forward") * rp.ops.norm_cdf(d1) - pl.col("strike") * rp.ops.norm_cdf(d1 - x * pl.col("years").sqrt())

# Solve price(x) = the quoted price for x in [0.01, 3], on every row.
implied = quotes.rheon.with_windows(vol=rp.ops.invert(price, "price", 0.01, 3.0, increasing=True))
print(implied["vol"].round(6).to_list())
```

```text
[0.15, 0.25, 0.4]
```

Each volatility comes back to six places. The root is given within about its
tolerance, `abs_tol` (`2e-12` by default), of where the formula crosses the
price.

## Rows the output holds back or leaves out

`with_windows` returns each row once every window over it has its value
([Which rows a window holds](../WINDOWS.md#which-rows-a-window-holds));
under `group`, a window that looks ahead needs `clock`.

**Two things keep a row out of the output: `partial="drop"` (each
operator's `partial` sets what a window cut short by a gap gives), and
`save_state=`, which saves for the next run the rows still waiting for a
window when the input ends.** Without `save_state=`, those rows come out
with their open windows null. [The edges of a window](../WINDOWS.md#the-edges-of-a-window-gaps-sessions-and-resets)
says what `partial` does to a window that a gap or a session change cuts
short, and [Resume a window run](resume-a-window-run.md) shows how to go on
from the saved state.
