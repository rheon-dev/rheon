<!-- kind: how-to -->
# Choose Holt's smoothing

This how-to is for anyone who fits `holt`, the baseline that extrapolates
a target's own level and trend, and needs to set how fast each forgets. It
sets the level's memory with `half_life`, the trend's with
`trend_half_life`, and turns the trend off with `trend=False` for a flat
prediction. It also reads the fit's forecast several spans of the clock
ahead, and starts the fit from a level and trend known in advance.

## Prerequisites

These steps need the library:

- rheon installed with Polars, with numpy for the recipes, which build their
  own data and save it to a parquet file.
- Optionally a [clock](../GLOSSARY.md#time) column, with the `gap_cap` a
  clock requires. Without one, each row is one clock unit. The recipes'
  clock `t` steps by 1 a row, the same as no clock.
- The parameters of
  [`rheon.spec.holt`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.holt),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#holt--holts-linear-trend) gives its update
  equation.

## Set how fast the level and the trend forget

`holt` keeps a level and a trend for each target, and predicts the level
plus the trend times the clock since the target was last seen. Each
forgets at a [half-life](../GLOSSARY.md#time) of its own.

**The level forgets at the spec's `half_life`, as every model's decay
does.** `level_half_life` is refused, with a message naming `half_life`.

1. **Give the level's memory as `half_life`,** in clock units. A short one
   follows a level that wanders, and a long one averages out more noise.
2. **Give the trend's memory as `trend_half_life`.** By default it is four
   times the level's half-life, so the trend forgets four times more
   slowly than the level.
3. **For the whole history's drift, give `trend_half_life=float("inf")`.**
   The slope then takes the line fit's gain. With `half_life=float("inf")`
   as well, the trend is exactly the weighted least-squares slope of the
   target on the clock. Beside a finite level half-life the slope learns
   from residuals against a level that forgets, and lands near the line
   fit's slope: 0.2% to 1% of it off at a level half-life of 5 over 3,000
   rows of a line in noise.

## Make the prediction flat

**For a flat prediction, give `trend=False`:** simple exponential
smoothing, whose level is the target's exponentially weighted mean, with
the trend held at zero.

1. **Give the spec `trend=False` and a `half_life`.** The level is then
   the weighted mean of the targets seen, each weighed by its weight times
   `0.5 ** (age / half_life)`.
2. **Leave `trend_half_life` out.** The spec refuses it beside
   `trend=False`.

The recipe plants a line of slope 0.05 in noise, over 3,000 rows. It fits
the line fit (both half-lives `inf`), a trend that is the whole history's
drift beside a level half-life of 5, and a flat prediction at a half-life
of 20. It prints each beside an independent computation of the same
quantity: numpy's least-squares line, and Polars' own exponentially
weighted mean. This code builds its own data:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# A line of slope 0.05 in noise, one row a clock unit.
rng = np.random.default_rng(2)
n = 3_000
t = np.arange(n, dtype=float)
y = 10.0 + 0.05 * t + rng.standard_normal(n)
pl.DataFrame({"t": t, "y": y}).write_parquet("line.parquet")

# The line fit, the whole history's drift beside a short level half-life, and a flat prediction.
common = dict(targets=["y"], clock="t", gap_cap=10.0)
inf = float("inf")
specs = [
    rp.spec.holt("line_fit", half_life=inf, trend_half_life=inf, **common),
    rp.spec.holt("drift", half_life=5.0, trend_half_life=inf, **common),
    rp.spec.holt("flat", half_life=20.0, trend=False, **common),
]
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("line.parquet"))
fitted = {(s, term): c for s, term, c in bank.coef().select("spec", "term", "coef").iter_rows()}

# Each fit beside an independent computation of the same quantity.
slope, _ = np.polyfit(t, y, 1)
ewm = pl.Series(y).ewm_mean(half_life=20.0, adjust=True)[-1]
print(f"line_fit trend {fitted['line_fit', 'trend']:.6f}, numpy's least-squares slope {slope:.6f} (planted 0.05)")
print(f"drift trend {fitted['drift', 'trend']:.6f}: {abs(fitted['drift', 'trend'] / slope - 1):.1%} off the line fit's")
print(f"flat level {fitted['flat', 'level']:.4f}, Polars' ewm_mean {ewm:.4f}, trend {fitted['flat', 'trend']}")
```

```text
line_fit trend 0.050031, numpy's least-squares slope 0.050031 (planted 0.05)
drift trend 0.050395: 0.7% off the line fit's
flat level 158.6659, Polars' ewm_mean 158.6659, trend 0.0
```

With both half-lives `inf`, the trend is numpy's least-squares slope. A
level half-life of 5 moves it 0.7% off that slope. Under `trend=False`, the
level is Polars' `ewm_mean` with `adjust=True`, and the trend is 0.

## Choose the half-lives from the stream's own errors

`half_life` takes a list, a [grid](../GLOSSARY.md#grids) fitted in one
pass, and `trend_half_life` takes one value. So each trend half-life takes
a spec of its own, each with a list of level half-lives.

1. **Make a builder of the spec with `functools.partial`,** giving
   `half_life` the list of level half-lives:
   `functools.partial(rheon.spec.holt, targets=["y"], half_life=[5.0, 20.0, 80.0])`.
2. **Score every pair with `rp.eval.grid_search`,** giving it the builder
   and `{"trend_half_life": [...]}`. It calls the builder once per trend
   half-life, and scores every pair on the rows each had not yet seen.
3. **Run the pair ranked 1 on the rows to come.** Read it with
   `table.filter(kind="candidate", rank=1).select("trend_half_life", "half_life")`.
   Report the `choice` row's error, since the rows that made the choice
   did not score it.

The recipe scores three level half-lives against three trend half-lives on
the line of the first recipe, whose noise has variance 1. This code reads
`line.parquet`, which the first recipe wrote:

```python
import functools

# One spec per trend half-life, each with a grid of three level half-lives: 9 fits.
holt = functools.partial(rp.spec.holt, targets=["y"], clock="t", gap_cap=10.0, half_life=[5.0, 20.0, 80.0])
table = rp.eval.grid_search(pl.scan_parquet("line.parquet"), holt, {"trend_half_life": [100.0, 1_000.0, inf]})

# The three best pairs, and what choosing from earlier rows earned.
for trend, level, mse in table.filter(kind="candidate").sort("rank").head(3).select("trend_half_life", "half_life", "mse").iter_rows():
    print(f"level half-life {level:>2g}, trend half-life {trend:>4g}: mse {mse:.4f}")
print(f"chosen from earlier rows: mse {table.filter(kind='choice')['mse'].item():.4f} (the noise alone: 1.00)")
```

```text
level half-life 80, trend half-life  inf: mse 1.0038
level half-life 80, trend half-life 1000: mse 1.0040
level half-life 80, trend half-life  100: mse 1.0066
chosen from earlier rows: mse 1.0046 (the noise alone: 1.00)
```

On a line whose slope never changes, the longest memories rank first.

On a trend that wanders, a shorter trend half-life ranks first. A row's
textbook gain on the level is `α = 1 − 2^(−1/half_life)` once the weight
has saturated, so a level half-life of 8 rows is an `α` of 0.083. The
recipe prints each `α` beside its half-life. This code builds its own data:

```python
import functools

import numpy as np
import polars as pl

from rheon import polars as rp

# A local linear trend: the slope wanders, and the level follows it with steps of its own.
rng = np.random.default_rng(12)
n = 30_000
slope = np.cumsum(rng.normal(0, 0.002, n))
level = np.cumsum(slope + rng.normal(0, 0.1, n))
pl.DataFrame({"t": np.arange(n, dtype=float), "y": level + rng.standard_normal(n)}).write_parquet("trend.parquet")

# One spec per trend half-life, each a grid of five level half-lives: 25 fits.
holt = functools.partial(rp.spec.holt, targets=["y"], clock="t", gap_cap=5.0, half_life=[2.0, 4.0, 8.0, 16.0, 32.0])
table = rp.eval.grid_search(pl.scan_parquet("trend.parquet"), holt, {"trend_half_life": [25.0, 100.0, 400.0, 1_600.0, float("inf")]})

# The three best pairs, and what choosing from earlier rows earned.
for trend, level, mse in table.filter(kind="candidate").sort("rank").head(3).select("trend_half_life", "half_life", "mse").iter_rows():
    print(f"level half-life {level:>2.0f} (alpha {1 - 2 ** (-1 / level):.3f}), trend half-life {trend:>4g}: mse {mse:.4f}")
print(f"chosen from earlier rows: mse {table.filter(kind='choice')['mse'].item():.4f}")
```

```text
level half-life  8 (alpha 0.083), trend half-life   25: mse 1.1331
level half-life  4 (alpha 0.159), trend half-life  100: mse 1.1362
level half-life  4 (alpha 0.159), trend half-life   25: mse 1.1401
chosen from earlier rows: mse 1.1342
```

A level half-life of 8 rows with a trend half-life of 25 ranks first.
The trend forgets faster than its default, four times the level's, because
the planted slope wanders. Choosing from earlier rows earned 1.1342
against the 1.1331 the winner shows over the same rows.

## Forecast several spans ahead

`pred_<t>` is the forecast of the row itself. `forecast_spans` adds the
forecast a span `Δ` of the clock past each row, `forecast_h<Δ>_<t>`, and
its integral over the span, `forecast_sum_h<Δ>_<t>`, such as the total of
the next 10 units. Each is read before the row is learned, as `pred_<t>`
is. A span is on the clock, never a count of rows, since the clock of the
rows to come is not known. `kalman` takes `forecast_spans` too, and
`garch` takes `forecast_rows` for its variance.

1. **Give the spec `forecast_spans=[10, 100]`,** a list of spans in clock
   units, or a duration such as `"30d"` on a temporal clock. A dict names
   each one's fields.
2. **Run the query, and read `forecast_h10_<t>` and
   `forecast_sum_h10_<t>` on each row.**

This code forecasts the line of [Make the prediction
flat](#make-the-prediction-flat) 10 and 100 units past each row, and
reads the forecasts at its last row:

```python
# The line's level and trend, and forecasts 10 and 100 clock units past each row.
ahead = rp.spec.holt("ahead", targets=["y"], clock="t", gap_cap=10.0, half_life=80.0,
                     trend_half_life=float("inf"), forecast_spans=[10, 100])
out = pl.scan_parquet("line.parquet").rheon.fit_predict([ahead]).collect()
last = out.select("t", pl.col("ahead").struct.unnest()).row(-1, named=True)
for span in (10, 100):
    truth = 10.0 + 0.05 * (last["t"] + span)                     # the planted line, span units past the last row
    print(f"{span:>3} past t = {last['t']:.0f}: forecast {last[f'forecast_h{span}_y']:.2f}, "
          f"the line {truth:.2f}; summed over the span {last[f'forecast_sum_h{span}_y']:.1f}")
```

```text
 10 past t = 2999: forecast 160.51, the line 160.45; summed over the span 1602.6
100 past t = 2999: forecast 165.01, the line 164.95; summed over the span 16250.7
```

Both forecasts are within 0.06 of the line. `forecast_spans` is refused
beside `seasonal`, `damping_half_life` or `start="heuristic"`.

## Start from a known level and trend

By default `holt` starts with no weight: its first row sets the level, and
its first few rows' level and trend rest on one or two rows. Where the
level and trend are known before the stream starts, from an earlier fit or
from another library, `start="known"` begins from them. Every gain is then
the fixed one from the first row, `α = 1 − 2^(−1/half_life)` for the
level, as in statsmodels' `ExponentialSmoothing`.

1. **Give `start="known"`, with `initial_level` and `initial_trend`,**
   the states one clock unit before the first row. `initial_trend` is per
   unit of the clock, where statsmodels' is per row. Give a list of each
   for several targets.
2. **Give `min_weight=0`.** The model's weight starts at 0, so the
   default `min_weight` withholds the first row, although the known start
   predicts it.
3. **Leave the half-lives as you chose them.** They set the gains, as
   they do for the default start.
4. **Run the query, and read the first rows' predictions.**

This code fits the line of [Make the prediction
flat](#make-the-prediction-flat) from the default start and from the
line's own level and trend, and compares their errors over the first rows:

```python
# 1 to 3. The default start, and a start from the line's level and trend one unit before the first row.
common = dict(targets=["y"], clock="t", gap_cap=10.0, half_life=80.0, trend_half_life=320.0, min_weight=0.0)
specs = [
    rp.spec.holt("warm", **common),
    rp.spec.holt("known", start="known", initial_level=9.95, initial_trend=0.05, **common),
]
out = pl.scan_parquet("line.parquet").rheon.fit_predict(specs).collect()

# 4. Each start's mean squared error over the first rows and over the rest (the noise alone: 1.00).
for name in ("warm", "known"):
    err = out.select(sq=(pl.col("y") - pl.col(name).struct.field("pred_y")) ** 2)["sq"]
    print(f"{name:>5}: first prediction {out[name].struct.field('pred_y')[0]}, mse rows 0-9 {err[:10].mean():.2f}, "
          f"rows 10-99 {err[10:100].mean():.2f}, rows 100 on {err[100:].mean():.2f}")
```

```text
 warm: first prediction None, mse rows 0-9 3.21, rows 10-99 0.96, rows 100 on 1.01
known: first prediction 10.0, mse rows 0-9 1.22, rows 10-99 0.88, rows 100 on 1.01
```

The default start has no prediction for the first row, which only sets
its level, and its next nine miss by three times the noise, while its
trend rests on a few noisy rows. The known start predicts the first row
at the line's 10.0, and its first ten rows miss by about the noise. From
row 100 on the two starts predict alike, since both have forgotten where
they began.

## Check the result

**Read the level and the trend with `bank.coef()`.** Its `term` column
names them `level` and `trend`, as the recipe reads them. On a target
whose drift you know, the trend under `trend_half_life=inf` should stand
near it.

**Compare `holt` with the regression it is a baseline for.** Run both in
one bank with `emit_sigma=True`, and compare their `sigma` fields
(`sigma_y` for a target `y`), the spread of each model's error.
[`holt`'s entry](../MODELS.md#holt--holts-linear-trend) in MODELS.md runs
that comparison, with a test of which predicts closer.
