<!-- kind: how-to -->
# Remove splits and dividends from a price series

Eliminate artificial jumps caused by stock splits and ex-dividend drops before running streaming windows or models. Build a causal forward adjustment factor and total-return index in a Polars [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) before the [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads). Then run window operators on the smooth index, map levels back into current share units, and carry state across chunks.

## Prerequisites

Prepare the library, daily prices, and corporate actions:

- rheon installed with Polars, plus NumPy for the self-contained recipe data.
- One row per symbol and trading day with closing `price`, `split_ratio`, and `dividend`. Set `split_ratio` to new shares per old share (`2.0` on a 2-for-1 split effective date, `1.0` otherwise) and `dividend` to cash paid per pre-ex-date share on the ex-date (`0.0` otherwise). Always take both from a corporate-actions feed rather than inferring splits from raw drops.
- A [clock](../GLOSSARY.md#time) column (`day`, a trading-day counter — see [Choose the clock](#choose-the-clock)).

## Build the factor and the index before the bank

One share held at the prior close becomes `split_ratio` shares at today's close (each worth $P_t$) plus `dividend` cash on an ex-date. That single-day gain defines the **forward factor**:

```math
f_t = \frac{P_t s_t + D_t}{P_{t-1}}
```

Here $P_t$ is the close, $s_t$ is `split_ratio`, and $D_t$ is `dividend`. On ordinary days ($s_t = 1$, $D_t = 0$), $f_t$ reduces to $P_t / P_{t-1}$. On a 2-for-1 split or ex-dividend date, $s_t$ and $D_t$ cancel the mechanical price drop so $f_t$ reflects only the market move. Multiplying factors forward from $I_0 = 1$ on each symbol's first day builds a jump-free **total-return index**:

```math
I_t = I_{t-1} f_t
```

Compute the index in Polars before calling `.rheon.with_windows`:

1. **Sort by `(symbol, clock)`** so lagged closes and cumulative products stay ordered within each symbol.
2. **Compute `factor` using `shift(1).over("symbol")`,** filling each symbol's opening null with `1.0`.
3. **Accumulate `index` with `cum_prod().over("symbol")`.**
4. **Sort back into global clock order** with `maintain_order=True`, which `.rheon.with_windows` requires across groups ([Make features that look back over the stream](make-window-features.md)).
5. **Run `.rheon.with_windows` on `index`** with `group="symbol"`.

`shift` and `cum_prod` cross row boundaries and belong in the Polars query before rheon. Passing either inside a window formula fails with an error naming the method. Window formulas evaluate element-wise per chunk, so cross-row operations would break at chunk boundaries.

This self-contained recipe simulates 60 trading days for `AAA` (2-for-1 split on day 30) and `BBB` (`2.00` dividend on day 45). It compares 10-day half-life means of raw `price` versus `index`, then demonstrates the formula refusal:

<details>
<summary>Generate synthetic input data (<code>prices.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 60 trading days for AAA (2-for-1 split on day 30) and BBB (2.00 dividend on day 45).
rng = np.random.default_rng(7)
frames = []
for symbol, start, split_on, dividend_on in [("AAA", 100.0, 30, -1), ("BBB", 40.0, -1, 45)]:
    day = np.arange(60)
    split = np.where(day == split_on, 2.0, 1.0)                  # new shares per old share
    dividend = np.where(day == dividend_on, 2.0, 0.0)            # cash per share on ex-date
    # Simulate market total returns, then apply mechanical split and dividend drops to quoted prices.
    growth = np.exp(rng.normal(0.0004, 0.01, 60))
    growth[0] = 1.0
    price = np.empty(60)
    price[0] = start
    for t in range(1, 60):
        price[t] = (price[t - 1] * growth[t] - dividend[t]) / split[t]   # quoted ex-event close
    frames.append(pl.DataFrame({"symbol": symbol, "day": day, "price": price.round(4),
                                "split_ratio": split, "dividend": dividend}))
pl.concat(frames).write_parquet("prices.parquet")
```

</details>

```python
import re

import polars as pl
from rheon import polars as rp

# 1 to 3. Build per-symbol forward factor and total-return index in Polars.
yesterday = pl.col("price").shift(1).over("symbol")                      # null on each symbol's opening row
with_index = (
    pl.scan_parquet("prices.parquet")
    .sort("symbol", "day")                                               # 1. order within each symbol
    .with_columns(factor=((pl.col("price") * pl.col("split_ratio") + pl.col("dividend")) / yesterday).fill_null(1.0))   # 2
    .with_columns(index=pl.col("factor").cum_prod().over("symbol"))      # 3
)

# 4 & 5. Restore global clock order and compute 10-day EW means on raw price vs. index.
means = (
    with_index.sort("day", "symbol", maintain_order=True)                # 4. global clock order
    .rheon.with_windows(                                                 # 5. streaming window features
        raw_mean=rp.ops.ewm_mean("price", half_life=10),                 # distorted by split/dividend drops
        index_mean=rp.ops.ewm_mean("index", half_life=10),               # continuous total-return average
        clock="day", gap_cap=5, group="symbol",
    )
    .collect()
)

# Compare day-over-day changes on each corporate-action date.
def row(symbol, day):
    return means.filter((pl.col("symbol") == symbol) & (pl.col("day") == day)).row(0, named=True)

for symbol, day in [("AAA", 30), ("BBB", 45)]:
    before, now = row(symbol, day - 1), row(symbol, day)
    print(f"{symbol}, day {day}: price {now['price'] / before['price'] - 1:+.1%}, "
          f"mean of the raw price {now['raw_mean'] / before['raw_mean'] - 1:+.1%}, "
          f"mean of the index {now['index_mean'] / before['index_mean'] - 1:+.1%}")

# Confirm that non-element-wise methods like shift are rejected inside window formulas.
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

On `AAA`'s split day, the raw price plunges `50.7%`, dragging the raw mean down `3.6%` immediately and distorting it for several half-lives, while `index_mean` reflects only the true `−0.5%` market move. `BBB`'s `−5.7%` ex-dividend drop similarly vanishes from `index_mean` (`−0.1%`).

## Read the level in today's price units

**Convert `index_mean` ($E_t$) back into today's quoted share units as $\text{level}_t = E_t P_t / I_t$:**

```python
with_level = means.with_columns(level=pl.col("index_mean") * pl.col("price") / pl.col("index"))
```

Because $E_t = \sum_i w_i I_i$ is linear in $I_t$, multiplying by $P_t / I_t$ restates every historical close $P_i$ as $I_i P_t / I_t$ in today's shares with dividends reinvested. Equivalently, rescaling a running mean between day $t-1$ and day $t$ by $(P_t / P_{t-1}) / f_t$ gives the same `level`. That factor is $1$ on normal days, $1 / s_t$ on a pure split, and $P_t / (P_t + D_t)$ on a pure dividend ([Check the result](#check-the-result)).

Because `level` adjusts into current share units (`~47` beside `AAA`'s post-split price of `44`, versus `~92` for `raw_mean`), **dimensionless ratios such as `price / level` stay completely continuous across splits and ex-dates:**

```python
# Compare raw vs. adjusted price-to-mean ratios across each event date.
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

The total-return index credits dividends as reinvested returns. **To strip out the ex-date drop without crediting the dividend as a gain, divide $P_t s_t$ by $P_{t-1} - D_t$:**

```math
f_t = \frac{P_t s_t}{P_{t-1} - D_t}
```

This equals the split-adjusted ratio $P_t s_t / P_{t-1}$ divided by $c_t = (P_{t-1} - D_t) / P_{t-1}$, matching price-only back-adjustment while remaining strictly forward-looking. **To adjust for splits only (keeping ex-dividend drops in the series),** set $D_t = 0$ so $f_t = P_t s_t / P_{t-1}$.

This recipe contrasts `BBB`'s total-return and price-only factors on day 45 and cumulative indexes at day 59:

```python
# Build the price-only factor (removing the ex-date drop without crediting dividend return).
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

Vendor adjusted closes work backward from the latest download date, introducing two problems for online modeling and backtesting:

- **Look-ahead dependence:** Day 10's back-adjusted close already incorporates splits occurring months afterward. The forward index at day `t` depends strictly on observations up to day `t`.
- **Rewritten history:** Every new split rescales all historical prices, invalidating [saved states](../GLOSSARY.md#saving-and-serving) and cached features from prior runs. A forward index leaves all past values untouched whenever a new corporate action occurs.

## Feed it a stream in chunks

**Carry each symbol's final `price` and `index` across chunk boundaries whenever streams arrive incrementally.** Without carried state, `shift(1)` and `cum_prod()` reset on every chunk, hiding splits on a chunk's opening day and breaking $P_t / I_t$ continuity. Save the per-symbol carry table alongside your bank or [window run](resume-a-window-run.md) `save_state`/`load_state` file:

1. **Persist each symbol's final `price` and `index`** to Parquet (`carry.parquet`) after processing each chunk.
2. **Left-join that table onto the incoming chunk by `symbol`,** filling `shift(1)`'s null first row with `last_price` and multiplying `cum_prod()` by `last_index`.
3. **Sort by `(symbol, day)` immediately after the join** so `shift` and `cum_prod` see guaranteed order.

This recipe splits `prices.parquet` into days 0–29 and days 30–59 (right across `AAA`'s day-30 split) and compares the chunked index against a single pass:

```python
def adjust(chunk, carried):
    """The factor and the index of a chunk, from the last price and last index of the chunk before."""
    start = carried if carried is not None else pl.LazyFrame(      # empty carry table on opening chunk
        schema={"symbol": pl.String, "last_price": pl.Float64, "last_index": pl.Float64})
    return (
        chunk.join(start, on="symbol", how="left")                                         # 2. attach carried state
        .sort("symbol", "day")                                                             # 3. restore per-symbol order
        .with_columns(last_index=pl.col("last_index").fill_null(1.0),
                      before=pl.col("price").shift(1).over("symbol").fill_null(pl.col("last_price")))
        .with_columns(factor=((pl.col("price") * pl.col("split_ratio") + pl.col("dividend")) / pl.col("before")).fill_null(1.0))
        .with_columns(index=pl.col("last_index") * pl.col("factor").cum_prod().over("symbol"))
        .drop("last_price", "last_index", "before")
    )

prices = pl.scan_parquet("prices.parquet")
whole = adjust(prices, None).collect()                                 # single-pass reference

# 1. Process chunk 1 (days 0..29) and persist each symbol's final price and index.
first = adjust(prices.filter(pl.col("day") < 30), None).collect()
carry = first.group_by("symbol").agg(last_price=pl.col("price").last(), last_index=pl.col("index").last())
carry.write_parquet("carry.parquet")                                   # store beside saved model state

# 2 & 3. Resume chunk 2 (days 30..59) from carry.parquet and compare against the single pass.
second = adjust(prices.filter(pl.col("day") >= 30), pl.scan_parquet("carry.parquet")).collect()
split = pl.concat([first, second]).sort("symbol", "day")
print(f"two chunks: {first.height} rows, then {second.height}; largest gap from one run's index "
      f"{(split['index'] - whole['index']).abs().max():.1e}")
```

```text
two chunks: 60 rows, then 60; largest gap from one run's index 5.6e-16
```

The chunked index matches the single-pass run within `5.6e-16` (floating-point rounding of products grouped differently).

## Choose the clock

**Use a trading-day counter when decay should count sessions traded, or a `Date`/`Datetime` clock when decay should count calendar time:**

- **Trading-day counter (`day`):** One step equals one trading session, so weekends and holidays add zero decay, and `half_life` or `window_size` counts trading days. Derive counters from your exchange calendar (for example `pl.col("date").rank("dense") - 1` over the full calendar) so numbering stays continuous across chunks. Set `gap_cap` in trading days so halted symbols reset windows across long absences.
- **Calendar `Date`/`Datetime` clock:** Specify durations such as `half_life="14d"`. Weekends age the fit by two days, and a 30-calendar-day span holds ~21 trading days—appropriate for calendar-driven phenomena like accrued interest or news decay.

## Key parameters

Choose the corporate-action formula, chunk carry state, and clock scale across your adjustment pipeline with these options:

| option | when to set it | effect |
|---|---|---|
| `split_ratio`, `dividend` | every symbol-day row | Expresses new shares per old share (`1.0` normally) and cash per pre-ex-date share (`0.0` normally) to cancel mechanical jumps. |
| Total-return vs. price-only factor | building `factor` before `.rheon.with_windows` | $(P_t s_t + D_t) / P_{t-1}$ credits dividends as gains; $P_t s_t / (P_{t-1} - D_t)$ strips ex-date drops without crediting dividends. |
| `level = index_mean * price / index` | converting index averages back to share units | Restates any linear window summary of `index` in today's quoted share units so `price / level` stays continuous. |
| `carry.parquet` (`last_price`, `last_index`) | feeding incremental chunks | Preserves `shift(1)` and `cum_prod()` continuity across chunk cuts; store beside your bank or window state file. |
| `clock` (`day` vs. `Date`/`Datetime`) and `gap_cap` | `.rheon.with_windows` and bank specs | Trading-day counters skip weekend decay; calendar clocks decay across weekends and reset halted symbols past `gap_cap`. |

## Check the result

**Verify `level` against a hand-rescaled EWMA matching Polars' `ewm_mean_by` recursion.** Rescale the prior mean by $`(P_t / P_{t-1}) / f_t`$, decay by $`0.5^{\Delta\text{clock} / \text{half\_life}}`$, blend in today's close, and confirm that `factor` equals the raw ratio on every non-event day:

```python
# Recompute AAA's level by rescaling the prior EWMA on each day, decaying, and blending today's close.
decay = 0.5 ** (1 / 10)                                    # 1-day step at a 10-day half-life
aaa = with_level.filter(pl.col("symbol") == "AAA")
by_hand = [aaa["price"][0]]
for t in range(1, aaa.height):
    rescale = (aaa["price"][t] / aaa["price"][t - 1]) / aaa["factor"][t]    # 1.0 normally, 0.5 on the 2-for-1 split
    by_hand.append(decay * by_hand[-1] * rescale + (1 - decay) * aaa["price"][t])
print(f"largest gap between the level and the rescaled mean: {(aaa['level'] - pl.Series(by_hand)).abs().max():.1e}")

# Confirm factor equals raw price ratio on every day without a split or dividend.
ratios = aaa.with_columns(ratio=pl.col("price") / pl.col("price").shift(1)).filter(
    pl.col("split_ratio") == 1.0, pl.col("dividend") == 0.0, pl.col("day") > 0)
print(f"largest gap between factor and price ratio on a day with no event: {(ratios['factor'] - ratios['ratio']).abs().max():.1e}")
```

```text
largest gap between the level and the rescaled mean: 5.7e-14
largest gap between factor and price ratio on a day with no event: 0.0e+00
```

Use this table to troubleshoot common adjustment issues:

| what you see | what it means | what to do |
|---|---|---|
| `price / mean` plunges by the split factor on a split date | the window operator read raw `price` | run windows on `index` and scale back via `index_mean * price / index` |
| `factor` jumps far from `1.0` on a day with no corporate action | missing split or dividend record | backfill the corporate-actions feed (a factor near `2.0` or `0.5` points to a missed split) |
| `factor` jumps far from `1.0` on an ex-dividend date | `dividend` is quoted in post-split or mismatched units | express `dividend` per pre-ex-date share in the same currency/units as `price` |
| `index` snaps back to `1.0` at every chunk boundary | chunk did not carry prior state | join carried `last_price` and `last_index` before computing factors |
| formula error naming `shift` or `cum_prod` | cross-row method placed inside `.rheon.with_windows` | compute `shift`/`cum_prod` in Polars `with_columns` before calling `.rheon.with_windows` |
| symbol rows appear out of clock order | an unconstrained join or shuffle preceded `shift`/`cum_prod` | sort by `(symbol, clock)` right before `shift`/`cum_prod`, then by `(clock, symbol)` before rheon |

If your feed already carries clean total returns without price jumps, pass them straight into [Make features that look back over the stream](make-window-features.md). For asynchronous tick series, see [Align series that tick at their own times](align-series-that-tick-at-their-own-times.md).

## Next steps

Extend this workflow with these related guides and references:

- [Make features that look back over the stream](make-window-features.md) — compute unweighted rolling and exponentially weighted window features over the adjusted index.
- [Resume a window run](resume-a-window-run.md) — pair `.rheon.with_windows` `save_state`/`load_state` with your per-symbol carry table.
- [Checkpoint a pipeline of stages](checkpoint-a-pipeline-of-stages.md) — persist window and model-bank stages atomically in one file.
- [Put rows in clock order](put-rows-in-clock-order.md) — maintain global `(clock, symbol)` ordering after joins and chunked loads.
