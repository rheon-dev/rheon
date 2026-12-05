<!-- kind: how-to -->
# Make seasonal features

This how-to is for anyone whose target has a daily or weekly pattern,
such as an hourly load that peaks each evening and drops at weekends. It
makes the pattern into columns a model weighs with its other features. One
way is Fourier terms of the row's phase in the day or week, with
`rp.ops.fourier`. The other is a profile of each hour learned from the
stream itself, with `rp.ops.ewm_profile`.

## Prerequisites

These steps need the library and a stream with a temporal clock:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- A `Datetime` or `Date` [clock](../GLOSSARY.md#time) column, the rows in
  clock order. A zoned `Datetime` is read on its wall clock in its own
  zone, so a daily term peaks at the same local hour in summer and winter.
- A model that takes features, such as `ewridge`. [Make features that look
  back over the stream](make-window-features.md) shows how
  `.rheon.with_windows` adds window columns before a bank.

## Add Fourier terms of the day and the week

A Fourier term is the sine or cosine of the row's phase in a period: its
hour in the day, or its hour in the week. A few pairs of them describe a
smooth cycle, and the model fits their weights as it fits any feature. A
term reads the row's own clock alone, so it needs no state and no window.

1. **Add the terms with `rp.ops.fourier(clock, period=..., harmonics=...)`
   in `with_columns`.** It returns a list of expressions, so unpack it with
   `*`. Each harmonic gives a sine and a cosine, named
   `{clock}_sin{i}_{period}` and `{clock}_cos{i}_{period}`.
2. **Give one set for each cycle**, such as `period="1d"` and
   `period="1w"`. A weekly period starts on Monday, as Polars'
   `dt.truncate` starts a week.
3. **Give more harmonics for a sharper shape.** One harmonic is a single
   smooth wave a period. A morning and an evening peak need three or four
   a day.
4. **Name the terms in the model's `features`.**

This code builds ten weeks of hourly load with a morning and an evening
peak and a weekend drop of 15. It fits one model on the daily terms and
one on the daily and weekly terms:

```python
from datetime import datetime

import numpy as np
import polars as pl
from rheon import polars as rp

# Ten weeks of hourly load: peaks at 08:00 and 19:00, 15 lower at weekends, noise of 3.
rng = np.random.default_rng(17)
ts = pl.datetime_range(datetime(2024, 1, 1), datetime(2024, 3, 10, 23), "1h", eager=True)
hour = ts.dt.hour().to_numpy().astype(float)
weekend = ts.dt.weekday().to_numpy() >= 6
daily = 20 * np.exp(-((hour - 8) ** 2) / 2) + 25 * np.exp(-((hour - 19) ** 2) / 8)
load = 100 + daily - 15 * weekend + rng.normal(0, 3, len(ts))
pl.DataFrame({"ts": ts, "load": load}).write_parquet("load.parquet")

# 1 to 3. Four harmonics of the day and three of the week.
terms = pl.scan_parquet("load.parquet").with_columns(
    *rp.ops.fourier("ts", period="1d", harmonics=4),
    *rp.ops.fourier("ts", period="1w", harmonics=3),
)
day = [c for c in terms.collect_schema().names() if c.endswith("_1d")]
week = [c for c in terms.collect_schema().names() if c.endswith("_1w")]
print(day)

# 4. The terms as features.
fit = dict(targets=["load"], clock="ts", half_life="14d", gap_cap="2h")
specs = [
    rp.spec.ewridge("day", features=day, **fit),
    rp.spec.ewridge("day_week", features=day + week, **fit),
]
out = terms.rheon.fit_predict(specs).collect()

# Each model's prediction error from February on.
late = out.filter(pl.col("ts") >= datetime(2024, 2, 1))
for s in ("day", "day_week"):
    print(f"{s}: {((late[s].struct.field('pred_load') - late['load']) ** 2).mean() ** 0.5:.2f}")
```

```text
['ts_sin1_1d', 'ts_cos1_1d', 'ts_sin2_1d', 'ts_cos2_1d', 'ts_sin3_1d', 'ts_cos3_1d', 'ts_sin4_1d', 'ts_cos4_1d']
day: 8.00
day_week: 4.51
```

The noise alone would leave an error of 3. The daily terms find the two
peaks, but not the weekend. The weekly terms take it in part: a step from
Friday to Saturday is not a smooth wave, and three harmonics round it off.

**For a season that follows the calendar, such as the day of the month or
of the year, use `rp.ops.calendar_fourier(clock, every="1mo", harmonics=...)`.**
A month or a year has no fixed length, so `fourier` refuses `"1mo"`, and
`calendar_fourier` reads the row's share of its own month or year.

## Learn the profile of each hour from the stream

`rp.ops.ewm_profile` keeps a decayed mean of the column for each phase of
a period, such as each of the 168 hours of a week, and gives each row the
value at its own phase. It learns any shape, a step included, and follows
a pattern that changes, at the cost of a state of 56 bytes a phase.

1. **Call `rp.ops.ewm_profile` on the target with a `period` and `bins`,**
   such as `period="1w", bins=168` for each hour of the week.
2. **Give `closed="left"`,** so the profile a row reads holds no row of its
   own time, the row itself included. Without it, the profile of a row
   holds the row's own target, and a model that reads it learns its own
   answer.
3. **Give a `half_life`** for how fast an old week's row loses weight
   against a newer one in its phase.
4. **Compute it with `.rheon.with_windows`, and name it in `features`.** A
   phase is null until a row has reached it, so the first week's rows are
   not learned.

This code learns the weekly profile of the same load and fits a model on
it:

```python
# 1 to 4. Each hour of the week's usual load, from the rows before it.
usual = pl.scan_parquet("load.parquet").rheon.with_windows(
    typical=rp.ops.ewm_profile("load", period="1w", bins=168, half_life="14d", closed="left"),
    clock="ts", gap_cap="2h",
)
out = usual.rheon.fit_predict([rp.spec.ewridge("profile", features=["typical"], **fit)]).collect()
late = out.filter(pl.col("ts") >= datetime(2024, 2, 1))
print(f"rows with no profile yet: {out['typical'].is_null().sum()}")
print(f"profile: {((late['profile'].struct.field('pred_load') - late['load']) ** 2).mean() ** 0.5:.2f}")
```

```text
rows with no profile yet: 168
profile: 3.47
```

The profile holds the weekend step, so its error is close to the noise's
3.

## Check the result

**Compare each model's error, over rows after it has learned, with the
spread of what no feature can predict**, as the examples do. A seasonal
feature that helps brings the error down toward the noise.

| what you see | what it means | what to do |
|---|---|---|
| an error that `period` is a calendar unit | `fourier` takes a fixed span, and a month has none | use `rp.ops.calendar_fourier` with `every="1mo"`, `"1q"` or `"1y"` |
| an error that the clock is a float column | a phase is reduced in whole units, which a float has not got | cast the clock to an integer or a `Datetime` |
| a peak the model rounds off | too few harmonics for the shape | give more `harmonics`, or use `ewm_profile` with `bins` |
| the profile column null for the first period | a phase is read once a row has reached it | leave those rows out of the evaluation; the model skips them |
| a model fitted on the profile that looks too good | the profile holds the row's own target | give `closed="left"` |
| a daily peak an hour off for half the year | the clock is in UTC, and the pattern follows local time | give the clock its time zone with `dt.replace_time_zone`, or `dt.convert_time_zone` |

`rp.ops.stl` and `rp.ops.mstl` split a series into its trend, seasons and
remainder, as statsmodels' `STL` and `MSTL` do. Each value arrives a day
or more late, so use them to review a series after the fact, not as a
feature of the next row. [Seasonal terms, and STL and MSTL read
late](../WINDOWS.md#seasonal-terms-and-stl-and-mstl-read-late) explains
the delay, and [A profile by the phase of a
period](../WINDOWS.md#a-profile-by-the-phase-of-a-period) how a phase is
read. Every parameter is in the docstrings of
[`fourier`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.fourier),
[`calendar_fourier`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.calendar_fourier)
and
[`ewm_profile`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.ewm_profile).
[Find the periods in a series](find-the-periods-in-a-series.md) finds
which periods a series holds, and [Forecast a seasonal
series](forecast-a-seasonal-series.md) forecasts the series itself with a
seasonal ARIMA.
