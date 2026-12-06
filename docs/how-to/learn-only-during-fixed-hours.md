<!-- kind: how-to -->
# Learn only during fixed hours

This how-to is for anyone whose model should learn only inside a fixed
period of each trading day, such as the two hours after the open. The
time outside it, the evening, the weekend and a holiday, counts as no time
at all. The model still predicts every row there, but it neither learns
nor forgets. It builds a clock of *active time* as a column in the
[query](../GLOSSARY.md#the-model-bank-and-what-it-reads), gives the rows
outside the period a weight of 0, and reads a half-life in active hours.

## Prerequisites

These steps need the library, and a stream of timestamped rows:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- A timestamp column, here `ts`, in UTC or in any time zone, with the
  rows in time order ([Put the rows in clock
  order](put-rows-in-clock-order.md)).
- The period's start and length in the exchange's local time, the
  exchange's time zone, and the days it is closed on a weekday. The recipe
  uses a period from 10:00 for two hours, `America/New_York`, and one
  holiday. The period must not cross midnight, and the exchange's clock
  must not change for daylight saving inside it, as it may in an overnight
  session.

## Build the clock of active time in the query

A [clock](../GLOSSARY.md#time) is the column a model reads its time from,
and the model forgets as the clock moves on. **To make time outside the
period count as none, make a clock that moves only inside it.** For a
period of `LEN` nanoseconds, the clock of active time is:

`active_ns = trading_day_number * LEN + clip(nanoseconds since the period's start, 0, LEN)`

The trading day number counts the days the exchange was open before the
row's date. Each trading day then takes `LEN` of the clock, from its
number times `LEN` to one `LEN` more, and the rest of the day, and the
days the exchange is shut, take none:

| the row is | the clip gives | `active_ns` is |
|---|---|---|
| before the period, on a trading day | 0 | the day's number times `LEN`, which is where the previous trading day ended |
| in the period | the time into it | that, plus the time into the period |
| after the period, on a trading day | `LEN` | the day's number times `LEN`, plus `LEN`, where the day ended, and where the next trading day starts |
| on a weekend or a holiday | 0, set by the query | the number of the next trading day times `LEN`: where the last one ended |

So the active time does not move from the end of one period to the start
of the next, across an evening, a weekend or a holiday. Inside the period
it moves at the rate of the wall clock. The number is the same on a
weekend and on the Monday after it, since no trading day lies between
them. So the query sets the time into the period to 0 on a day the
exchange is shut.

**Add one nanosecond of clock for each real millisecond to the active
time.** Rows that share a clock value form one instant, and a
window reads an instant whole. Active time alone would give every row
from a period's end to the next period's start the same value, a night's
22 hours as one instant. The extra nanosecond for each millisecond since a
fixed date keeps real time in the order of the rows, so no two rows a
millisecond or more apart share a value, and the clock never ties across
the off hours. The cost is that active time runs a part in a million
fast: a night adds 79 milliseconds to the clock. [Measure what the
tie-break costs](#measure-what-the-tie-break-costs) puts a number on it.

1. **Number the trading days with `pl.business_day_count`,** from a fixed
   date and with the exchange's holidays. The count runs from the start
   date up to, and not including, the row's date. The recipe starts at
   2000-01-03. Take a date of your own if that does not suit you. Keep
   it for every run and every chunk of a stream: a state saved under one
   start reads its clock against that start.
2. **Take the time in the exchange's time zone,** with
   `dt.convert_time_zone`, as the wall-clock time since midnight less the
   period's start in nanoseconds. A time zone with daylight saving moves
   the wall clock with it, so the period stays at the same local time
   through the change.
3. **Add the number times `LEN` to the clipped time.** The clip turns the
   rows on either side of the period into the period's two ends.
4. **Add one nanosecond for each millisecond since the fixed date,** and
   make the clock a `Duration` with `pl.duration(nanoseconds=...)`. The
   clock must be an integer. A float clock near 4.5e7 seconds cannot hold
   a nanosecond: its steps are 7.5e-9 seconds, so the addition rounds
   away, and the ties come back without a sign.
5. **Compute it per row, in `with_columns`,** and never from a rank over
   the whole frame. A column made from each row's own values is the same
   whatever chunk the row arrives in, and a stream never has to hold more
   than a chunk. A `rank("dense")` over the frame's dates would number the
   days that are in the frame, so each chunk would start again from 0, and
   a trading day with no row would take no clock.

This code builds nine days of rows every 15 minutes from 08:00 to 16:00
local time, from Thursday 11 January 2024. They hold a weekend, a Monday
holiday (15 January) and six trading days. The target follows one
relation inside the period and another outside it, so a model that learned
outside it would show. The code prints the active time at each period's
end and at the next period's start, and the clock's smallest step:

```python
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
from rheon import polars as rp

# The exchange, its period and its calendar.
ZONE = "America/New_York"                      # the exchange's time zone
START_NS, LEN_NS = 10 * 3600 * 10**9, 2 * 3600 * 10**9   # the period starts at 10:00 and lasts two hours, in nanoseconds
BASE = date(2000, 1, 3)                        # the date the trading days are counted from
BASE_MS = 946_857_600_000                      # that date's midnight UTC, in milliseconds since the epoch
HOLIDAYS = [date(2024, 1, 15)]                 # a day the exchange is shut, on a weekday

# Nine days of rows every 15 minutes from 08:00 to 16:00 local time, then the zone, then UTC.
rng = np.random.default_rng(11)
local_times = [datetime(2024, 1, 11 + day, 8, 0) + timedelta(minutes=15 * k) for day in range(9) for k in range(33)]
n = len(local_times)
x0, x1 = rng.normal(size=n), rng.normal(size=n)
ts = pl.Series(local_times).dt.replace_time_zone(ZONE).dt.convert_time_zone("UTC")

# y follows 1.5 * x0 - 0.5 * x1 inside the period (after 10:00, up to 12:00), and -1.0 * x0 + 0.5 * x1 outside it.
inside = np.array([t.weekday() < 5 and t.date() not in HOLIDAYS and 10 * 60 < t.hour * 60 + t.minute <= 12 * 60 for t in local_times])
y = np.where(inside, 1.5 * x0 - 0.5 * x1, -1.0 * x0 + 0.5 * x1) + rng.normal(0.0, 0.3, n)
pl.DataFrame({"ts": ts, "x0": x0, "x1": x1, "y": y}).write_parquet("ticks.parquet")

# 1 to 3. Active time in nanoseconds, a column made from each row's own timestamp.
local = pl.col("ts").dt.convert_time_zone(ZONE)                                       # 2
open_day = local.dt.date().dt.is_business_day(holidays=HOLIDAYS)
wall = local.dt.replace_time_zone(None)                                                # the wall-clock time, no zone
ns_in = (wall - wall.dt.truncate("1d")).dt.total_nanoseconds() - START_NS              # nanoseconds since the period's start
days_before = pl.business_day_count(pl.lit(BASE), local.dt.date(), holidays=HOLIDAYS).cast(pl.Int64)   # 1
active_ns = days_before * LEN_NS + pl.when(open_day).then(ns_in.clip(0, LEN_NS)).otherwise(0)         # 3

# 4. One nanosecond of clock for each real millisecond since BASE, so no two rows a millisecond apart tie.
tie_break = pl.col("ts").dt.epoch("ms") - BASE_MS
clock = pl.duration(nanoseconds=active_ns + tie_break)

# 5. In the query, one row at a time, and in time order.
prepared = (
    pl.scan_parquet("ticks.parquet")
    .sort("ts", maintain_order=True)
    .with_columns(local=local, open_day=open_day, clock=clock, active_t=active_ns.cast(pl.Float64) / 1e9,
                  in_period=open_day & (ns_in > 0) & (ns_in <= LEN_NS))
)
ticks = prepared.collect()

# The clock at each period's end and at the next period's start, across an evening, a weekend and a holiday.
day = ticks.with_columns(hm=pl.col("local").dt.strftime("%H:%M")).filter(pl.col("open_day"))
ends, starts = day.filter(pl.col("hm") == "12:00"), day.filter(pl.col("hm") == "10:00")
for i in range(ends.height - 1):
    before, after = ends.row(i, named=True), starts.row(i + 1, named=True)
    print(f"{before['local']:%a %d %b} 12:00 -> {after['local']:%a %d %b} 10:00: active seconds "
          f"{before['active_t']:.0f} and {after['active_t']:.0f}; the clock moves {(after['clock'] - before['clock']).total_seconds() * 1000:.1f} ms")
steps = ticks["clock"].diff().drop_nulls()
print(f"the clock's smallest step is {steps.min()}, its largest {steps.max()}; it never ties: {(steps > timedelta(0)).all()}")
```

```text
Thu 11 Jan 12:00 -> Fri 12 Jan 10:00: active seconds 45136800 and 45136800; the clock moves 79.2 ms
Fri 12 Jan 12:00 -> Tue 16 Jan 10:00: active seconds 45144000 and 45144000; the clock moves 338.4 ms
Tue 16 Jan 12:00 -> Wed 17 Jan 10:00: active seconds 45151200 and 45151200; the clock moves 79.2 ms
Wed 17 Jan 12:00 -> Thu 18 Jan 10:00: active seconds 45158400 and 45158400; the clock moves 79.2 ms
Thu 18 Jan 12:00 -> Fri 19 Jan 10:00: active seconds 45165600 and 45165600; the clock moves 79.2 ms
the clock's smallest step is 0:00:00.000900, its largest 0:15:00.000900; it never ties: True
```

The active time has the same value at the end of each period and at the
start of the next. The clock differs by the real time between them,
79.2 ms across a night and 338.4 ms across the weekend and the holiday,
which sit between Friday's end and Tuesday's start. Its smallest step is
the 900 microseconds of two rows 15 minutes apart outside a period, and
it never ties.

## Give the rows outside the period a weight of 0

**To stop the model learning outside the period, give those rows a
weight of 0** in a column, and name it in the spec's `weight`. The
clock alone does not stop it: a row outside the period has a clock value
and would be learned at that value. The row's weight is what holds it
back. A row of weight 0 is predicted, but the model learns nothing from it
and it moves no clock: the next row decays as if it were not there ([Hold
a row back](hold-a-row-back.md) compares it with the other ways).

1. **Make the weight in `with_columns`,** 1 on a row in the period and 0
   on every other. The recipe's period is `(start, end]`: a row at its end
   is in and a row at its start is out. [Choose the period's
   edges](#choose-the-periods-edges) says what that choice means.
2. **Name the column in the spec's `weight`, and the clock in `clock`.**
   The spec takes `half_life` and `gap_cap` as durations, here active
   time, and `gap_cap` is required with a clock. [Choose the half-life in
   active time](#choose-the-half-life-in-active-time) says what to give.
3. **Fit the stream,** with `.rheon.fit_predict` on the query.

This code fits `ewridge` on the query, with a half-life of five active
hours, and a second fit with no weight, beside it. It reads the
coefficients each fit ends on, and checks that a row outside the period
is predicted from the coefficients the period left:

```python
# 1. A weight of 1 in the period, and 0 outside it.
learned = prepared.with_columns(w=pl.when(pl.col("in_period")).then(1.0).otherwise(0.0))

# 2. The clock, the half-life in active time, and the weight.
common = dict(targets=["y"], features=["x0", "x1"], clock="clock", half_life="5h", gap_cap="2h",
              min_weight=10.0, coef_every=0)
in_hours = rp.spec.ewridge("in_hours", weight="w", **common)
always = rp.spec.ewridge("always", **common)                             # the same model, learning every row

# 3. Fit the stream, and read each fit's last coefficients.
fit = learned.rheon.fit_predict([in_hours, always]).collect()
for name in ("in_hours", "always"):
    intercept, b0, b1 = fit[name].struct.field("coef").drop_nulls()[-1]
    print(f"{name:>8}: y = {intercept:+.2f} {b0:+.2f} * x0 {b1:+.2f} * x1")

# A row outside the period, predicted from the last fit the period left.
rows = fit.with_columns(pred=pl.col("in_hours").struct.field("pred_y"),
                        frozen=pl.col("in_hours").struct.field("coef").forward_fill())
off = rows.filter(pl.col("w") == 0.0, pl.col("pred").is_not_null(), pl.col("frozen").is_not_null())
by_hand = (off["frozen"].list.get(0) + off["frozen"].list.get(1) * off["x0"]
           + off["frozen"].list.get(2) * off["x1"])
print(f"{off.height} rows outside the period are predicted; largest gap from the coefficients "
      f"of the last row learned: {(by_hand - off['pred']).abs().max():.1e}")
```

```text
in_hours: y = +0.08 +1.56 * x0 -0.62 * x1
  always: y = +0.02 -0.66 * x0 +0.24 * x1
215 rows outside the period are predicted; largest gap from the coefficients of the last row learned: 0.0e+00
```

The model that learns in the period alone ends near the period's
relation, 1.5 and -0.5. The one that learns every row ends on a blend of
that relation and the one outside, as it learned the rows outside too.
Each row outside the period is predicted from the coefficients of the
last row learned, to the last digit. The prediction is made before the
row's own update, as any row's is, and a row of weight 0 has no update.

## Read what the model keeps across the off hours

**Nothing the model keeps moves outside the period.** The clock stands
still there for the model, since a row of weight 0 takes no step, so the
weight behind the fit, `weight_sum`, decays by nothing and the row adds
nothing to it. `weight_sum` on a row is the weight accumulated before the
row's own update and before its own decay. So it reads the same on every
row from the one after the period's last learned row to the next period's
first learned row, a night or a weekend on: that row's own step of the
clock has not been taken when it reads. This code reads `weight_sum`
across the weekend and the holiday, from Friday's 12:15 to Tuesday's
first learned row, at 10:15:

```python
# weight_sum on Friday's last row learned, and on every row from Friday 12:15 to Tuesday 10:15.
in_hours_rows = fit.with_columns(weight_sum=pl.col("in_hours").struct.field("weight_sum"))
friday_last = in_hours_rows.filter(pl.col("local") == pl.datetime(2024, 1, 12, 12, 0, time_zone=ZONE))
stretch = in_hours_rows.filter(pl.col("local") >= pl.datetime(2024, 1, 12, 12, 15, time_zone=ZONE),
                               pl.col("local") <= pl.datetime(2024, 1, 16, 10, 15, time_zone=ZONE))
print(f"Fri 12:00 reads {friday_last['weight_sum'][0]:.4f} before its own update; the {stretch.height} rows "
      f"from Fri 12:15 to Tue 10:15 read {stretch['weight_sum'].n_unique()} value, {stretch['weight_sum'][0]:.4f}")
```

```text
Fri 12:00 reads 11.9011 before its own update; the 125 rows from Fri 12:15 to Tue 10:15 read 1 value, 12.4957
```

## Measure what the tie-break costs

**Fit the same model on the exact clock, and compare.** The exact clock
is the active time in seconds as a float, with no tie-break. It ties
across the off hours, so it is the clock to compare with and not to use
for window features. This code runs it beside the tie-broken fit, and
reads how far `weight_sum` and the predictions are from it:

```python
# The exact clock of active seconds, as a float, beside the tie-broken one.
exact = learned.rheon.fit_predict([rp.spec.ewridge("exact", weight="w", **{**common, "clock": "active_t",
                                                                           "half_life": 5 * 3600.0, "gap_cap": 7200.0})]).collect()
exact_ws, exact_pred = exact["exact"].struct.field("weight_sum"), exact["exact"].struct.field("pred_y")
tie_ws, tie_pred = fit["in_hours"].struct.field("weight_sum"), fit["in_hours"].struct.field("pred_y")
both = exact_ws.is_not_null() & (exact_ws > 0)
print(f"against the exact clock: weight_sum off by at most {((tie_ws - exact_ws).abs() / exact_ws).filter(both).max():.1e} "
      f"of itself, predictions by {(tie_pred - exact_pred).abs().max():.1e}, on predictions up to {exact_pred.abs().max():.1f}")
```

```text
against the exact clock: weight_sum off by at most 1.3e-05 of itself, predictions by 4.6e-06, on predictions up to 4.0
```

The tie-break moves `weight_sum` by 1.3 parts in 100,000, and a
prediction by under 5e-6, on predictions of a scale of 4. That is the 79
milliseconds a night adds, against a half-life of five hours. It is far
below the noise of any half-life chosen from data.

## Choose the half-life in active time

**Give `half_life` as a duration, in active time.** A half-life of
`"5h"` is five active hours: a row's weight halves once five hours of the
periods have passed since it. With a period of two hours a day, that is
two and a half trading days, whatever is between them. For a half-life of
`d` trading days, give `d * 2` hours. The other ways to say how fast the
model forgets:

- **`window_size`,** the span the model keeps, in active time, such as
  `"5h"`, which cuts the rows older than it. With `half_life=float("inf")`
  the rows in it count evenly. [Forget rows past a
  window](forget-rows-past-a-window.md) has the weights at the window's
  edge.
- **`lam`,** the weight kept for each clock unit, is refused on a
  duration clock. Give `half_life`.

[Choose a ridge and a half-life](choose-a-ridge-and-half-life.md) has the
choice of the number itself, which is the same as on any clock.

## Choose the period's edges

**The period in this recipe is `(start, end]`:** a row at exactly
12:00:00 is in, and a row at exactly 10:00:00 is out. The weight is where
it is decided, with `ns_in > 0` and `ns_in <= LEN_NS`. It is a choice of
meaning. The right edge is the default of Polars' `rolling_*_by`, and a
row stamped at the end of the period then counts as the period's last.
**To learn on `[start, end)` instead,** write `ns_in >= 0` and
`ns_in < LEN_NS`. The clock does not need the choice, since a row at
either edge has the clock of the edge. The start of one period is where
the last one ended, and a row at the start is predicted either way.

The edges are those of the nanoseconds you take. The recipe reads the
wall clock exactly, so a row a nanosecond past 12:00:00 is out.

## Keep the clock's checks quiet

**The clock never steps back for rows in time order.** The bank refuses
a row whose clock is less than the last one's. Rows of weight 0 take no
part in that check, since they count in no clock and no step-back rule.
For the rows it learns, the clock rises with the timestamp, so
`on_step_back` has nothing to refuse. It still refuses a row that is
*late*. If the rows are not in time order, a row from earlier reads a
smaller clock than the one before it. So sort the query by `ts`, as the
recipe does ([Put the rows in clock order](put-rows-in-clock-order.md)).

**`gap_cap` does not apply on this clock,** when it is set at `"2h"`, the
period's length. It caps the step between two rows the model learns, and
the longest step in the recipe is 15 minutes, the spacing of its rows,
against a cap of two hours. A step from one period's last learned row to
the next period's first is the time left to the period's end plus the time
into the next, and no more. A trading day with no row at all, such as an
outage, adds the period's length to the next step. That step may reach
the cap, and then it ages the fit by `gap_cap` and no more, as a gap in
any stream does ([Handle sessions, gaps and steps
back](handle-sessions-gaps-and-steps-back.md)).

## Make window features on the same clock

**Window features on the same clock read active time too.** The window
operators of [Make features that look back over the
stream](make-window-features.md) take the clock the same way. A window of
`"1h"` is an hour of the periods, and a night is no part of it. The
operators read every row, a row of weight 0 included, since a weight
belongs to a model and the operators take none. **A feature column that
has values outside the period needs no mask to keep a row from reading a
later one:** the clock does not tie, so a row's window holds only the rows
up to it. **To keep the rows outside the period out of a window,** make
their input null, with `pl.when(in_period).then(...)`: an operator skips a
row with no value.

This code makes two window features of `x0`, which has values outside the
period. One is a maximum over the last hour of active time, of every row.
The other is an EW mean of the rows in the period. It then sets Friday's
09:45 value to 1000 in a copy, and checks that no row before it moves:

```python
# Two window features of x0, which has values outside the period too: the maximum over the last hour of active time, and an EW mean of the rows in the period.
features = dict(
    peak=rp.ops.rolling_max("x0", window_size="1h"),
    level=rp.ops.ewm_mean(pl.when(pl.col("in_period")).then(pl.col("x0")), half_life="5h"),
    clock="clock", gap_cap="2h",
)
windows = ticks.rheon.with_windows(**features)

# The same stream with Friday 09:45's x0 set to 1000, and the rows before it.
fri_0945 = pl.col("local") == pl.datetime(2024, 1, 12, 9, 45, time_zone=ZONE)
spiked = ticks.with_columns(x0=pl.when(fri_0945).then(1000.0).otherwise(pl.col("x0"))).rheon.with_windows(**features)
before = pl.col("local") < pl.datetime(2024, 1, 12, 9, 45, time_zone=ZONE)
print(f"{windows.filter(before).height} rows before Fri 09:45: peak unchanged "
      f"{windows.filter(before)['peak'].equals(spiked.filter(before)['peak'])}, level unchanged "
      f"{windows.filter(before)['level'].equals(spiked.filter(before)['level'])}")
thu = pl.col("local") == pl.datetime(2024, 1, 11, 12, 0, time_zone=ZONE)
print(f"Thu 12:00 reads a peak of {windows.filter(thu)['peak'][0]:.4f}, and still {spiked.filter(thu)['peak'][0]:.4f} "
      f"once Fri 09:45 holds 1000; Fri 09:45 itself reads {spiked.filter(fri_0945)['peak'][0]:.0f}")
```

```text
40 rows before Fri 09:45: peak unchanged True, level unchanged True
Thu 12:00 reads a peak of 0.8245, and still 0.8245 once Fri 09:45 holds 1000; Fri 09:45 itself reads 1000
```

Thursday's 12:00 row, the period's last, reads the same maximum whatever
Friday morning holds, and Friday's 09:45 row, which holds 1000, reads it.

## Resume a window run at midnight

**A window run can be saved and resumed on a file cut at midnight.** The
resumed run refuses a file that starts at the last clock value the saved
state read, since the rows there could be rows it already holds ([Resume a
window run](resume-a-window-run.md)). On this clock the first row of the
next file has a clock value of its own, so the cut is between two values.
This code cuts the stream after Thursday's last row, runs the two files
with `save_state` and `load_state`, and compares them with one run:

```python
# The window run in two files, cut at midnight after Thursday's last row, and resumed.
cut = ticks.filter(pl.col("local").dt.date() == date(2024, 1, 11)).height
ticks.head(cut).write_parquet("thursday.parquet")
ticks.slice(cut).write_parquet("rest.parquet")
first = pl.scan_parquet("thursday.parquet").rheon.with_windows(**features, save_state="windows.state").collect()
rest = pl.scan_parquet("rest.parquet").rheon.with_windows(**features, load_state="windows.state").collect()
print(f"two files, cut at midnight: {first.height} rows, then {rest.height}; they equal one run: {pl.concat([first, rest]).equals(windows)}")
```

```text
two files, cut at midnight: 33 rows, then 264; they equal one run: True
```

## Check that no row reads a later row

**Change a row, and check that no row before it moves.** A row's
prediction and its window feature are made from the rows up to it, so a
change to one row's values leaves every earlier row's output as it was.
This code changes Friday's first learned row, at 10:15, in a copy: its
`x0` and its target. It runs the model and the window features again,
and compares the rows before it:

```python
# A copy with Friday 10:15's x0 and target changed, and the rows before that row, in both runs.
first_of_friday = pl.col("local") == pl.datetime(2024, 1, 12, 10, 15, time_zone=ZONE)
changed = learned.with_columns(x0=pl.when(first_of_friday).then(100.0).otherwise(pl.col("x0")),
                               y=pl.when(first_of_friday).then(-100.0).otherwise(pl.col("y")))
earlier = pl.col("local") < pl.datetime(2024, 1, 12, 10, 15, time_zone=ZONE)
fit_changed = changed.rheon.fit_predict([in_hours]).collect()
windows_changed = changed.collect().rheon.with_windows(**features)
same_fit = fit.filter(earlier)["in_hours"].equals(fit_changed.filter(earlier)["in_hours"])
same_windows = windows.filter(earlier).select("peak", "level").equals(windows_changed.filter(earlier).select("peak", "level"))
print(f"{fit.filter(earlier).height} rows before Fri 10:15: model output unchanged {same_fit}, window features unchanged {same_windows}")
```

```text
42 rows before Fri 10:15: model output unchanged True, window features unchanged True
```

## Know what `min_weight` sees

**`min_weight` is compared with `weight_sum`, so it counts active
time.** A prediction is withheld while `weight_sum` is under `min_weight`.
Outside the period `weight_sum` stands still, so a row outside it is
withheld only if the last row learned was. A night or a weekend never
takes the fit under the floor, since the weight one period leaves is the
weight the next starts from. The recipe sets `min_weight=10.0`. This code
counts the rows withheld each day:

```python
# The rows the fit withheld, by day.
withheld = (fit.with_columns(day=pl.col("local").dt.date(), pred=pl.col("in_hours").struct.field("pred_y"))
            .group_by("day", maintain_order=True).agg(rows=pl.col("pred").is_null().sum()))
by_day = {f"{day:%a %d %b}": rows for day, rows in withheld.iter_rows() if rows}
print(f"rows withheld below min_weight: {by_day}; none on the other {withheld.height - len(by_day)} days")
```

```text
rows withheld below min_weight: {'Thu 11 Jan': 33, 'Fri 12 Jan': 14}; none on the other 7 days
```

The 33 rows of Thursday are withheld, since the model has learned 8
rows by the end of the period, and holds under a weight of 10. Friday's
14 are withheld up to 11:15. The sixth row learned that day, at 11:30, is
the first to read a weight of 10. From there the fit is above the floor,
and a night or a weekend does not lower it, since a row outside the
period adds no weight and takes no step.

## Feed it a stream in chunks

**Chunks need no care beyond the clock's.** The clock is made from each
row's own timestamp, so a chunk gives its rows the same clock values the
whole stream does, and the model's state carries the rest from one chunk
to the next. This code feeds `learned` in two chunks, the first of 100
rows, which ends on the Sunday at 08:00, in the middle of the weekend, and
compares the output with the single run:

```python
# Two chunks, cut at row 100, on a Sunday morning outside the period.
bank = rp.ModelBank([in_hours])
rows = learned.collect()
two_chunks = pl.concat([bank.fit_predict(rows.head(100)), bank.fit_predict(rows.slice(100))])
print(f"cut after {rows['local'][99]:%a %H:%M}; two chunks equal one run: {two_chunks['in_hours'].equals(fit['in_hours'])}")
```

```text
cut after Sun 08:00; two chunks equal one run: True
```

## Check the result

**Read the weight back by hand, and the coefficients where learning
stopped.** The weight is a sum over the rows learned alone, each
decayed from its own clock to the clock of the last one learned. This
code does that for the last row of the stream, and compares it with the
model's `weight_sum` there:

```python
# weight_sum on the last row, by hand: each learned row's weight, decayed to the last learned row's clock.
learned_rows = in_hours_rows.filter(pl.col("w") == 1.0)
age = (learned_rows["clock"][-1] - learned_rows["clock"]).dt.total_seconds(fractional=True)
by_hand = (0.5 ** (age / (5 * 3600.0))).sum()
print(f"weight_sum on the last row: {in_hours_rows['weight_sum'][-1]:.6f}; by hand {by_hand:.6f}")
```

```text
weight_sum on the last row: 23.794537; by hand 23.794537
```

The clock's steps, printed with the clock at the start, are above 0 on
every row, so nothing ties.

| what you see | what it means | what to do |
|---|---|---|
| the coefficients move outside the period | the rows outside it have weight 1 | make the weight 0 where `in_period` is false, and name the column in `weight=` |
| a row outside the period has no prediction | the model has not yet learned enough weight to meet `min_weight`, or has learned nothing yet | wait for the periods to add the weight, or lower `min_weight`; [Decide when a model is ready](decide-when-a-model-is-ready.md) |
| a window feature on a row outside the period moves when a later row changes, or a resumed window run is refused at the cut | the clock has equal values across the off hours, so the rows share an instant | add the tie-break, as an integer `Duration`, and check that the clock's steps are all above 0 |
| the ties come back with a tie-break in the clock | the clock is a float, which rounds a nanosecond away | build the clock from integer nanoseconds with `pl.duration` |
| a refusal for a step back | the rows are not in time order, so a clock value is lower than the one before it | sort the query by the timestamp before the bank |
| the clock moves on a weekend or a holiday | the day is open in the query's calendar | give the holiday in `HOLIDAYS`, in the count and in `is_business_day` |
| the trading day's number is off by one near midnight UTC | the date was taken in UTC, not in the exchange's zone | take the date after `dt.convert_time_zone(ZONE)`, as the recipe does |
| a period one hour off on some days of the year | the time was taken in UTC, not in the exchange's zone | take the wall-clock time after `dt.convert_time_zone(ZONE)` |
| the same data gives a different clock in two chunks | the days were numbered by a rank over each chunk | number them with `business_day_count` from a fixed date, a column of the row alone |
