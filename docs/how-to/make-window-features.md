<!-- kind: how-to -->
# Make features that look back over the stream

Compute streaming backward-looking features—such as time-weighted moving averages, trailing VWAPs, trailing extrema, or per-row root-finding—as columns in a Polars lazy [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) before your [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) using `rp.ops` and `.rheon.with_windows`.

| task | jump to |
|---|---|
| Add trailing `ewm_*` features before a bank | [Add the features as columns before the bank](#add-the-features-as-columns-before-the-bank) |
| Compute a volume-weighted mean (VWAP) | [Make a weighted mean, such as a VWAP](#make-a-weighted-mean-such-as-a-vwap) |
| Handle simultaneous timestamps causally (`ties="prefix"`) | [Control tied timestamps with `ties`](#control-tied-timestamps-with-ties) |
| Chain a window over another window's output | [Window an operator's output](#window-an-operators-output) |
| Pick among all `rp.ops` operators | [Choose the operator for the feature](#choose-the-operator-for-the-feature) |
| Solve a per-row equation (`rp.ops.invert`, `rp.ops.unknown`) | [Solve an equation of the row for a feature](#solve-an-equation-of-the-row-for-a-feature) |

## Prerequisites

Prepare the library and a globally clock-ordered stream:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The recipes read `trades` (quotes interleaved with trades, saved as `trades.parquet`, where `mid` is present on every row and `side`, `quantity`, and `price` are null on quotes).
- A [clock](../GLOSSARY.md#time) column (`ts` here) and a required [`gap_cap`](../GLOSSARY.md#time). Any clock step exceeding `gap_cap` (such as a weekend) closes every window open across it.
- Rows sorted in clock order across all [groups](../GLOSSARY.md#the-model-bank-and-what-it-reads) as one stream ([Put rows in clock order](put-rows-in-clock-order.md)).

## Add the features as columns before the bank

Every [window operator](../GLOSSARY.md#fitting-a-model) in [`rp.ops`](https://rheon-dev.github.io/rheon/ops.html) returns a Polars expression (a column computation such as `pl.col("x") + 1`) evaluated over nearby rows on the clock. By default, windows look backward to form causal features in constant work per row—unlike Polars' `rolling`, which re-scans each window per row ([What a window operator costs](../PERFORMANCE.md#what-a-window-operator-costs)). See [How a window operator weighs the rows near each row](../WINDOWS.md) for exact weighting formulas.

1. **Write each feature as an element-wise Polars expression around a window operator.** Set `half_life` (decay pace) and optional `window_size` (hard cutoff) in clock units—numbers on numeric clocks, durations like `"10s"` on temporal clocks. For example, `pl.col("mid") - rp.ops.ewm_mean("mid", half_life="5s", window_size="2m")` measures deviation from a 2-minute [bounded EWMA](../GLOSSARY.md#fitting-a-model) (an exponentially weighted mean whose rows drop out past a window). See [allowed formula nodes](../WINDOWS.md#why-a-formula-around-the-operators-is-element-wise).
2. **Chain `.rheon.with_windows` on the query, passing each feature as a keyword argument or `.alias()`.** This calls [`rp.stream.with_windows(frame, name=formula, ...)`](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.with_windows) (available as `lf.rheon.with_windows(...)` or `df.rheon.with_windows(...)`) and appends the new columns.
3. **Pass shared clock settings once on the call:** `clock`, `gap_cap`, and optional `group` (for independent per-group windows).
4. **Derive any row-level target column with `with_columns`** after `with_windows`.
5. **Chain `.rheon.fit_predict` using matching clock settings** so windows and models share one clock policy.
6. **Execute the query.** Each output row contains the input columns, the new window features, and the spec's [output column](../GLOSSARY.md#what-a-bank-writes).

This recipe computes 5-second and 30-second mid-price trends from `trades.parquet` (from [Example data](../EXAMPLE-DATA.md)) and fits trade distance from mid on them:

```python
# Share one clock policy across both window features and the regression spec.
clock = dict(clock="ts", gap_cap="5m", group="symbol")             # shared clock settings
trends = pl.scan_parquet("trades.parquet").rheon.with_windows(    # 1 to 3: trailing bounded-EWMA trends
    trend_5s=pl.col("mid") - rp.ops.ewm_mean("mid", half_life="5s", window_size="2m"),
    trend_30s=pl.col("mid") - rp.ops.ewm_mean("mid", half_life="30s", window_size="2m"),
    **clock,
)
# 5. Regress trade distance from mid (null on quotes) on the two trailing trends.
by_trend = rp.spec.ewridge("by_trend", targets=["edge"], features=["trend_5s", "trend_30s"], half_life="30m", **clock)
fitted = (trends.with_columns(edge=(pl.col("price") - pl.col("mid")).abs())  # 4. row-level target
                .rheon.fit_predict([by_trend])
                .collect())                                         # 6. execute query
print(fitted.columns)
print(f"rows {fitted.height}, of which predicted {fitted['by_trend'].struct.field('pred_edge').count()}")
```

```text
['ts', 'symbol', 'mid', 'side', 'quantity', 'price', 'trend_5s', 'trend_30s', 'edge', 'by_trend']
rows 3000, of which predicted 2984
```

## Check the result

**Validate an operator on a single group against its Polars counterpart.** On single-symbol rows with distinct timestamps and no clock breaks, unbounded `rp.ops.ewm_mean` matches Polars' `ewm_mean_by`, and equal-weighted `rp.ops.ewm_sum(..., half_life=float("inf"))` matches Polars' `rolling_sum_by`. This check runs on `AAA` from `trades.parquet` ([Example data](../EXAMPLE-DATA.md)):

```python
aaa = pl.read_parquet("trades.parquet").filter(pl.col("symbol") == "AAA")   # single symbol
aaa.write_parquet("aaa.parquet")
# Compute unbounded EW mean and 1-minute volume with rheon.
ours = pl.scan_parquet("aaa.parquet").rheon.with_windows(
    mean=rp.ops.ewm_mean("mid", half_life="5s"),                                 # unbounded trailing EW mean
    volume=rp.ops.ewm_sum("quantity", half_life=float("inf"), window_size="1m"), # equal-weighted 1m volume
    clock="ts", gap_cap="5m",
).collect()
# Compute the identical quantities with Polars directly.
polars = aaa.with_columns(
    mean=pl.col("mid").ewm_mean_by("ts", half_life="5s"),
    volume=pl.col("quantity").fill_null(0.0).rolling_sum_by("ts", "1m"),    # quotes carry zero volume
)
for name in ["mean", "volume"]:
    print(f"{name}: largest difference from Polars {(ours[name] - polars[name]).abs().max():.12f}")
```

```text
mean: largest difference from Polars 0.000000000000
volume: largest difference from Polars 0.000000000000
```

## Make a weighted mean, such as a VWAP

**Compute a weighted mean (such as trailing VWAP) as the ratio of two decayed sums:** decayed notional (`price * quantity`) divided by decayed `quantity` (quotes carry null price/quantity and contribute nothing). To restrict to one side, place the same `when/then` expression inside both sums with `min_samples=1` so empty windows emit null instead of `0 / 0` (`NaN`). For forward-looking VWAP targets (`reverse=True`), see [Make a target that looks ahead](make-a-target-that-looks-ahead.md).

This recipe computes a mid trend, trailing 1-minute VWAP, and buy-side VWAP on `trades` ([Example data](../EXAMPLE-DATA.md)). It checks row 1,000 by hand against `0.5 ** (age / 10 s)`, then streams VWAP lazily to Parquet via `sink_parquet`:

```python
from datetime import timedelta

# Compute trailing 1-minute mid trend, all-trades VWAP, and buy-only VWAP.
notional = pl.col("price") * pl.col("quantity")
buys = pl.when(pl.col("side") == "buy")
last_minute = dict(half_life="10s", window_size="1m")
windowed = rp.stream.with_windows(
    trades,
    mid_trend=rp.ops.ewm_mean("mid", half_life="5s", window_size="1m") - pl.col("mid"),  # trailing 1m mid minus current mid
    vwap=rp.ops.ewm_sum(notional, **last_minute) / rp.ops.ewm_sum("quantity", **last_minute),      # 1m exponentially decayed VWAP
    buy_vwap=rp.ops.ewm_sum(buys.then(notional), min_samples=1, **last_minute) / rp.ops.ewm_sum(buys.then("quantity"), min_samples=1, **last_minute),   # null when no buy traded in 1m
    clock="ts", gap_cap="5m", group="symbol",
)
print(windowed.columns)

# Verify row 1000's VWAP by hand over its symbol's trades in (ts - 1m, ts].
row = windowed.row(1000, named=True)
behind = trades.filter(                                        # trades in (ts - 1m, ts] for the same symbol
    pl.col("symbol") == row["symbol"], pl.col("price").is_not_null(),
    pl.col("ts") > row["ts"] - timedelta(minutes=1), pl.col("ts") <= row["ts"],
)
weight = 0.5 ** ((row["ts"] - behind["ts"]).dt.total_microseconds() / 1e6 / 10)
by_hand = (weight * behind["price"] * behind["quantity"]).sum() / (weight * behind["quantity"]).sum()
print(f"row 1000: {behind.height} trades in the last minute; vwap {row['vwap']:.6f}, by hand {by_hand:.6f}")

# Stream the VWAP calculation directly from Parquet to Parquet in bounded memory.
(pl.scan_parquet("trades.parquet")
    .rheon.with_windows(vwap=rp.ops.ewm_sum(notional, **last_minute) / rp.ops.ewm_sum("quantity", **last_minute),
                         clock="ts", gap_cap="5m", group="symbol")
    .sink_parquet("with_windows.parquet"))     # writes lazily without holding the full stream in RAM
```

```text
['ts', 'symbol', 'mid', 'side', 'quantity', 'price', 'mid_trend', 'vwap', 'buy_vwap']
row 1000: 21 trades in the last minute; vwap 99.529989, by hand 99.529989
```

## Control tied timestamps with `ties`

**Set `ties="prefix"` on any window operator when multiple rows share one timestamp and each row may read only rows up to itself.** Every `ewm_*`, `rolling_*`, and `ewm_profile` operator accepts `ties="instant" | "prefix"`:

| `ties` setting | rows at the current timestamp included (when `closed` includes it) | live-stream causality | Polars equivalent |
|---|---|---|---|
| `"instant"` (default) | all rows sharing the current timestamp—including later rows at that timestamp | waits until the next distinct timestamp arrives | `rolling_*_by` |
| `"prefix"` | only rows at the current timestamp up to and including the current row in stream order | known immediately as each row arrives | `ewm_mean_by(...).forward_fill()`, or `rolling_*_by` on the prefix up to each row |

Under `"instant"`, a quote or fill arriving early inside a millisecond burst reads subsequent fills carrying the same millisecond timestamp. Under `"prefix"`, no backward window reads any subsequent row of its own timestamp. Both settings agree whenever `closed` excludes the current timestamp (`"left"` or `"none"`) and match bit-for-bit on streams with unique timestamps. For forward-looking windows (`reverse=True`), see [Tied timestamps on look-ahead targets](make-a-target-that-looks-ahead.md#tied-timestamps-on-look-ahead-targets).

This recipe places two null rows ahead of `x = 9.0` at the same timestamp `t = 2` to contrast both settings:

```python
# Tied timestamps at t = 2: two null rows arrive before x = 9.0 at the same stamp.
tied_rows = pl.DataFrame({"t": [0, 1, 2, 2, 2, 3], "x": [1.0, 3.0, None, None, 9.0, None]})
tied_out = rp.stream.with_windows(
    tied_rows,
    instant=rp.ops.ewm_mean("x", half_life=2.0),                 # default: reads all rows at t = 2 together
    prefix=rp.ops.ewm_mean("x", half_life=2.0, ties="prefix"),   # causal: reads only rows up to the current row
    clock="t", gap_cap=10.0,
)
print("instant:", tied_out["instant"].round(4).to_list())
print("prefix: ", tied_out["prefix"].round(4).to_list())
```

```text
instant: [1.0, 1.5858, 3.7574, 3.7574, 3.7574, 3.7574]
prefix:  [1.0, 1.5858, 1.5858, 1.5858, 3.7574, 3.7574]
```

Under `"instant"`, the two null rows at `t = 2` already reflect the `9.0` arriving afterward (`3.7574`). Under `"prefix"`, they retain `1.5858` until the `9.0` row itself arrives.

## Feed the rows in clock order across groups

**`with_windows` requires global clock order across all groups as one stream.** Alongside each group's clock, it tracks the global clock across groups. Any global [step back](../GLOSSARY.md#time) refuses the chunk (naming the row) unless `restart_after_step_back` resets all groups' windows or `on_step_back="skip"` skips late rows with null formula outputs. A global gap past `gap_cap` closes every group's open windows.

Sort group-ordered input with `sort("ts", maintain_order=True)` before calling `with_windows`. Unordered query steps draw an `OrderNotGuaranteedWarning`. Refusals arrive as `ValueError` under py-polars 2.0 and `polars.exceptions.ComputeError` with the same message under 1.x. This check runs on `trades` ([Example data](../EXAMPLE-DATA.md)):

```python
import re

# Group-sorted input steps backward globally across symbols and is refused.
by_symbol = trades.sort("symbol")                          # all AAA rows followed by all BBB rows
try:
    rp.stream.with_windows(by_symbol, mid_mean=rp.ops.ewm_mean("mid", half_life="5s"),
                           clock="ts", gap_cap="5m", group="symbol")
except (ValueError, pl.exceptions.ComputeError) as e:
    print(re.search(r'clock column .* at row \d+', str(e)).group())
# Restoring global timestamp order allows the identical call to succeed.
in_order = by_symbol.sort("ts", maintain_order=True)       # global clock order across symbols
print(rp.stream.with_windows(in_order, mid_mean=rp.ops.ewm_mean("mid", half_life="5s"),
                             clock="ts", gap_cap="5m", group="symbol").height)
```

```text
clock column "ts" steps back by 24m45s118ms961us at row 1502
3000
```

## Window an operator's output

To compute a window over another window's result—such as smoothing a trailing volume rate—chain two `.rheon.with_windows` calls. Window operators accept element-wise expressions and `rp.ops.increment`, but nesting one window operator directly inside another is refused when constructed.

1. **Emit the inner operator as a named column** in the first `.rheon.with_windows` call.
2. **Apply the outer operator to that column** in a chained second `.rheon.with_windows` call using the same clock settings.

This recipe differentiates a cumulative volume feed (`rp.ops.increment`) into a 30-second volume rate (`ewm_rate`), then smooths it with a 2-minute `ewm_mean` on `trades.parquet` ([Example data](../EXAMPLE-DATA.md)), where each symbol averages `1.56` units/s:

```python
clock = dict(clock="ts", gap_cap="5m", group="symbol")
volume = (
    pl.scan_parquet("trades.parquet")
    .with_columns(cum_volume=pl.col("quantity").cum_sum().over("symbol"))   # cumulative volume, null on quotes
    .rheon.with_windows(                                                    # 1. inner operator over increments
        volume_rate=rp.ops.ewm_rate(rp.ops.increment("cum_volume"), half_life="30s", window_size="5m"),   # units/s
        **clock,
    )
    .rheon.with_windows(                                                    # 2. outer mean over volume_rate
        rate_trend=rp.ops.ewm_mean("volume_rate", half_life="2m", window_size="10m"),
        **clock,
    )
    .collect()
)
# Compare each symbol's median rate and smoothed trend against the stream-wide trade rate.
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

All `rp.ops` operators run together inside a single `.rheon.with_windows` pass. Stateful unweighted-window, cross-group, and seasonal operators bound per-group state via `max_state_bytes`, and `with_windows` bounds total multi-group memory via `max_total_bytes` ([Bound memory](bound-memory.md)).

| feature needed | `rp.ops` operator(s) |
|---|---|
| decayed mean, spread, sum, rate, or quantile | `ewm_mean`, `ewm_std`, `ewm_var`, `ewm_sum`, `ewm_rate`, `ewm_quantile` |
| skewness, kurtosis, or lagged moments | `ewm_moments` |
| exact unweighted max, min, quantile, or rank (matching Polars `rolling_*_by`) | `rolling_max`, `rolling_min`, `rolling_quantile`, `rolling_rank` |
| cross-sectional mean, spread, quantile, rank, or reference group at one timestamp | `cross_mean`, `cross_std`, `cross_quantile`, `cross_rank`, `cross_ref` |
| periodic seasonal profile (for example, hour-of-day spread) | `ewm_profile` |
| streaming STL / MSTL seasonal decomposition (behind a lag) | `stl`, `mstl` |
| stateless Fourier phase terms (no window state needed) | `fourier`, `calendar_fourier` |
| feed timing health and consecutive-value runs | `clock_step`, `clock_lag`, `clock_drift`, `run_length` |
| tick-rule trade sign and column step differences | `tick_sign`, `increment` |
| per-row monotonic equation root (such as implied volatility) | `invert`, `unknown`, `norm_cdf` ([Solve an equation of the row for a feature](#solve-an-equation-of-the-row-for-a-feature)) |

See [WINDOWS.md](../WINDOWS.md) for every operator's definition and reference oracle, plus dedicated guides for [seasonal features](make-seasonal-features.md), [cross-group comparisons](compare-each-group-with-the-others.md), [feed timing](watch-a-feeds-timing.md), and [`tick_sign` bars](aggregate-ticks-into-bars.md).

1. **Select an operator from the table and build its expression** as in [Add the features as columns before the bank](#add-the-features-as-columns-before-the-bank).
2. **Pass it to `.rheon.with_windows` alongside any other operators and shared clock keywords.**

This recipe combines four operators on `trades.parquet` ([Example data](../EXAMPLE-DATA.md)): 1-minute max trade price, 5-minute 90th-percentile mid, tick-rule trade sign, and decayed arrival spacing:

```python
clock = dict(clock="ts", gap_cap="5m", group="symbol")
more = (
    pl.scan_parquet("trades.parquet")
    .rheon.with_windows(
        high_1m=rp.ops.rolling_max("price", window_size="1m"),                   # trailing 1m highest trade price
        mid_q90=rp.ops.rolling_quantile("mid", quantile=0.9, window_size="5m"),  # trailing 5m 90th percentile of mid
        sign=rp.ops.tick_sign("price"),                                          # +1 buy / -1 sell by tick rule
        step=rp.ops.clock_step("ts", half_life="1m"),                            # decayed mean inter-arrival time (s)
        **clock,
    )
    .collect()
)
# Summarize each symbol's final row and cumulative tick-signed volume.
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

On temporal clocks, `clock_step` reports in seconds. Quotes lack a trade `price`, so their `sign` is null and excluded from signed volume.

## Solve an equation of the row for a feature

**Use `rp.ops.invert` with `rp.ops.unknown()` to solve a monotonic per-row equation directly in Rust with zero Python overhead per row**—for example, inverting Black's pricing formula for implied volatility. `rp.ops.unknown()` acts as a column placeholder that composes with element-wise Polars arithmetic and `rp.ops.norm_cdf`.

1. **Write the left-hand side `f(x)` as a Polars expression of `x = rp.ops.unknown()`.**
2. **Wrap it in `rp.ops.invert(f, equals, lo, hi, increasing=...)`,** specifying the target column or constant (`equals`), root bracket `[lo, hi]`, and monotonicity (`increasing=True` or `False`).
3. **Evaluate it in `.rheon.with_windows`**, standalone or alongside window operators. Rows with missing inputs or unbracketed roots return null. Pass `detail=True` to inspect `withheld_reason`.

This self-contained recipe prices three options via Black-76 at volatilities `[0.15, 0.25, 0.40]`, then recovers all three volatilities in Rust:

```python
from math import erf, log, sqrt

def black76_call(f, k, t, vol):                        # undiscounted Black-76 call price on a forward
    d1 = (log(f / k) + 0.5 * vol * vol * t) / (vol * sqrt(t))
    n = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    return f * n(d1) - k * n(d1 - vol * sqrt(t))

# Generate three quoted call prices from known volatilities.
vols = [0.15, 0.25, 0.40]
quotes = pl.DataFrame({"forward": [100.0, 100.0, 100.0], "strike": [90.0, 100.0, 120.0], "years": [0.5, 1.0, 2.0]})
quotes = quotes.with_columns(price=pl.Series([black76_call(f, k, t, v) for (f, k, t), v in zip(quotes.rows(), vols)]))

# Express Black-76 as a Polars formula of the unknown volatility x.
x = rp.ops.unknown()
d1 = ((pl.col("forward") / pl.col("strike")).log() + 0.5 * x * x * pl.col("years")) / (x * pl.col("years").sqrt())
price = pl.col("forward") * rp.ops.norm_cdf(d1) - pl.col("strike") * rp.ops.norm_cdf(d1 - x * pl.col("years").sqrt())

# Invert price(x) == quoted price over [0.01, 3.0] on every row.
implied = quotes.rheon.with_windows(vol=rp.ops.invert(price, "price", 0.01, 3.0, increasing=True))
print(implied["vol"].round(6).to_list())
```

```text
[0.15, 0.25, 0.4]
```

Every implied volatility matches the planted truth. Roots are certified within `abs_tol` (`2e-12` by default).

## Rows the output holds back or leaves out

`with_windows` emits each row once every window touching it has resolved ([Which rows a window holds](../WINDOWS.md#which-rows-a-window-holds)). When `group` is set, any forward-looking window (`reverse=True`) requires an explicit `clock` column.

**Only two settings keep rows out of the emitted frame: `partial="drop"` and `save_state=`.** Setting `partial="drop"` drops rows whose window was cut short by a gap or boundary, while `save_state=` holds unresolved tail rows in state for the next run. Without `save_state=`, trailing rows with open windows are emitted with null window values. See [window edges and `partial`](../WINDOWS.md#the-edges-of-a-window-gaps-sessions-and-resets) and [Resume a window run](resume-a-window-run.md).
