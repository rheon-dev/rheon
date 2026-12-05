<!-- kind: how-to -->
# Find the periods in a series

This how-to is for anyone who wants to know which cycles a series holds,
such as a daily and a weekly rhythm in an hourly load, before modeling
them. It reads the power of the series at a grid of periods with
`spectral`, an exponentially weighted Fourier transform, and picks out the
periods whose power stands above the rest. For readings that arrive at
uneven times it uses the Lomb-Scargle power.

## Prerequisites

These steps need the library and the series:

- rheon installed with Polars, and numpy for the recipes. Each recipe
  builds its own data and saves it to a parquet file.
- The series as a column in [clock](../GLOSSARY.md#time) order: one row
  a step, or a clock column of the time of each row.
- The parameters of
  [`rheon.spec.spectral`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.spectral),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#spectral--how-strong-is-each-cycle) gives the
  update equations.

## Scan a grid of periods

`spectral` keeps, for each period, a running Fourier sum of the target,
and writes its power on each row. With no decay and a row every
`spacing`, the power is scipy's `periodogram` of the rows so far at those
frequencies. A period the series holds has a power far above the median
over the grid, which is the noise's level.

1. **Give `periods` a grid of the periods to test,** in clock units or
   rows, from twice `spacing` up to a few times the longest cycle you
   expect. A step of half a unit keeps a peak from falling between two
   periods. At most 4,096 periods.
2. **Give `half_life=float("inf")`** to read the whole series, or a
   number of rows to read the recent ones.
3. **Read the last row's `power_p<k>_<t>`,** `k` each period's place in
   `periods`, and put the periods and powers in a frame.
4. **Keep the local peaks, largest first,** and compare them with the
   median power.

This code draws 12 weeks of an hourly load with a daily and a weekly
cycle, and scans periods from 2 hours to 400:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 12 weeks of an hourly load: a daily cycle of amplitude 0.8, a weekly one of 0.5, and noise of variance 1.
rng = np.random.default_rng(25)
hours = np.arange(24 * 7 * 12, dtype=float)
cycles = 0.8 * np.sin(2 * np.pi * hours / 24) + 0.5 * np.sin(2 * np.pi * hours / 168 + 1.0)
pl.DataFrame({"load": cycles + rng.standard_normal(hours.size)}).write_parquet("load.parquet")

# 1 and 2. The power at every half hour of period from 2 hours to 400, over the whole series.
periods = [float(p) for p in np.arange(2.0, 400.0, 0.5)]
spec = rp.spec.spectral("s", targets=["load"], periods=periods, half_life=float("inf"))
last = pl.scan_parquet("load.parquet").rheon.fit_predict([spec]).collect()["s"][-1]

# 3 and 4. The local peaks, largest first, beside the median power.
def peaks(last, target):
    power = pl.DataFrame({"period": periods, "power": [last[f"power_p{k}_{target}"] for k in range(len(periods))]})
    is_peak = (pl.col("power") > pl.col("power").shift(1)) & (pl.col("power") > pl.col("power").shift(-1))
    print(f"median power {power['power'].median():.3g}")
    for period, p in power.filter(is_peak).sort("power", descending=True).head(4).iter_rows():
        print(f"period {period:g}: power {p:.3g}")

peaks(last, "load")
```

```text
median power 1.71
period 24: power 630
period 167.5: power 272
period 150: power 22.5
period 231: power 17.9
```

The daily and weekly cycles, at 24 and 167.5 hours, stand more than a
hundred times above the median. The next peaks, at 150 and 231 hours, are
twelve times lower than the weekly one: they sit on either side of it,
where the weekly cycle leaks into the periods near its own.

## Scan a series read at uneven times

The Lomb-Scargle power needs no even clock. For each period it fits a
sine and a cosine of that period to the rows by weighted least squares,
and reports the share of the series' variance they explain, between 0
and 1.

1. **Give `clock` the column of each row's time, and `gap_cap`,** past
   which a gap empties the sums, since the phase across it is not known.
2. **Give `method="lomb_scargle"`.** It takes any finite period, and no
   `spacing` or `scaling`.
3. **Read the peaks as in the scan above.** A peak's power is the share
   of the variance its cycle explains.

This code draws 1,400 readings of the same load at random times, about
an hour and a half apart:

```python
# The same cycles, read at random times about 1.5 hours apart.
t = np.cumsum(rng.exponential(1.5, 1_400))
cycles = 0.8 * np.sin(2 * np.pi * t / 24) + 0.5 * np.sin(2 * np.pi * t / 168 + 1.0)
pl.DataFrame({"hour": t, "load": cycles + rng.standard_normal(t.size)}).write_parquet("uneven.parquet")

# 1 to 3. The Lomb-Scargle power on the readings' own clock.
spec = rp.spec.spectral("s", targets=["load"], periods=periods, method="lomb_scargle",
                        clock="hour", gap_cap=48.0, half_life=float("inf"))
peaks(pl.scan_parquet("uneven.parquet").rheon.fit_predict([spec]).collect()["s"][-1], "load")
```

```text
median power 0.000905
period 24: power 0.21
period 168: power 0.0763
period 30: power 0.00886
period 45.5: power 0.00798
```

The daily cycle explains about a fifth of the variance, and the weekly
one less than a tenth. A sine of amplitude 0.8 has a variance of 0.32,
which is 22% of the series' 1.445, so the daily share is what was
planted.

## Check the result

**Plant a cycle of a known period in a copy of the series,** and check
that the scan finds it at that period. **Compare each peak with the
median power,** not with zero: every period has some power from the
noise.

| what you see | what it means | what to do |
|---|---|---|
| a cluster of peaks next to a strong one | side lobes: a strong cycle leaks into the periods near it | read the largest peak of the cluster as the cycle |
| a peak at half or a third of a cycle's period | a harmonic: the cycle is not a pure sine, such as a load with a sharp morning peak | keep the harmonic as a second term when you model the cycle |
| an error that a period is below twice `spacing` | the default method cannot read a period shorter than two rows | start the grid at twice `spacing`, or use `method="lomb_scargle"` |
| every power null after a long gap | a gap past `gap_cap` empties the sums | give a longer `gap_cap` |
| the powers of a long period jump from row to row | the series holds few cycles of that period | read periods up to a fraction of the series' length |

Every parameter is in `spectral`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.spectral),
and the fields in [OUTPUTS.md](../OUTPUTS.md#spectral). [Find what a
model misses](find-what-the-model-misses.md#find-a-cycle-the-residuals-still-hold)
reads the cycles a model's residuals still hold. Once you know the
periods, [Make seasonal features](make-seasonal-features.md) gives a
model each cycle as features, and [Forecast a seasonal
series](forecast-a-seasonal-series.md) forecasts the series with a
seasonal ARIMA.
