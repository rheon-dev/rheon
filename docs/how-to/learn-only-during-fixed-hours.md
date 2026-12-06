<!-- kind: how-to -->
# Learn only during fixed hours

This how-to is for anyone whose model should learn only inside a fixed
period of each trading day, such as the two hours after the open. The
time outside it, the evening, the weekend and a holiday, counts as no time
at all. The model still predicts every row there, but it neither learns
nor forgets. It builds a clock of *active time* as a column
in the [query](../GLOSSARY.md#the-model-bank-and-what-it-reads), gives the
rows outside the period a weight of 0, and reads a half-life in active
hours.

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
period of `LEN` seconds, the clock of active time is:

`active_t = trading_day_number * LEN + clip(seconds since the period's start, 0, LEN)`

The trading day number counts the days the exchange was open before the
row's date. Each trading day then takes `LEN` of the clock, from its
number times `LEN` to one `LEN` more, and the rest of the day, and the
days the exchange is shut, take none:

| the row is | the clip gives | `active_t` is |
|---|---|---|
| before the period, on a trading day | 0 | the day's number times `LEN`, which is where the previous trading day ended |
| in the period | the seconds into it | that, plus the seconds into the period |
| after the period, on a trading day | `LEN` | the day's number times `LEN`, plus `LEN`, where the day ended, and where the next trading day starts |
| on a weekend or a holiday | 0, set by the query | the number of the next trading day times `LEN`: where the last one ended |

So the clock does not move from the end of one period to the start of the
next, across an evening, a weekend or a holiday. Inside the period it
moves at the rate of the wall clock. The number is the same on a weekend
and on the Monday after it, since no trading day lies between them. So
the query sets the seconds into the period to 0 on a day the exchange is
shut.

1. **Number the trading days with `pl.business_day_count`,** from a fixed
   date and with the exchange's holidays. The count runs from the start
   date up to, and not including, the row's date. The recipe starts at
   2000-01-03. Take a date of your own if that does not suit you. Keep
   it for every run and every chunk of a stream: a state saved under one
   start reads its clock against that start.
2. **Take the seconds in the exchange's time zone,** with
   `dt.convert_time_zone`, as the hour, minute and second of the local
   time less the period's start in seconds. A time zone with daylight
   saving moves the wall clock with it, so the period stays at the same
   local time through the change.
3. **Add the number times `LEN` to the clipped seconds.** The clip turns
   the rows on either side of the period into the period's two ends, and
   `LEN` is a number of seconds, so the clock is in seconds.
4. **Compute it per row, in `with_columns`,** and never from a rank over
   the whole frame. A column made from each row's own values is the same
   whatever chunk the row arrives in, and a stream never has to hold more
   than a chunk. A `rank("dense")` over the frame's dates would number the
   days that are in the frame, so each chunk would start again from 0, and
   a trading day with no row would take no clock.

This code builds nine days of rows every 15 minutes from 08:00 to 16:00
local time, from Thursday 11 January 2024. They hold a weekend, a Monday
holiday (15 January) and six trading days. The target follows one
relation inside the period and another outside it, so a model that learned
outside it would show:

```python
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
from rheon import polars as rp

ZONE = "America/New_York"                      # the exchange's time zone
START, LEN = 10 * 3600, 2 * 3600               # the period starts at 10:00 and lasts two hours, in seconds
BASE = date(2000, 1, 3)                        # the date the trading days are counted from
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

# 1 to 3. The clock of active time, a column made from each row's own timestamp.
local = pl.col("ts").dt.convert_time_zone(ZONE)                                       # 2
open_day = local.dt.date().dt.is_business_day(holidays=HOLIDAYS)
seconds_in = (local.dt.hour().cast(pl.Float64) * 3600 + local.dt.minute().cast(pl.Float64) * 60
              + local.dt.second().cast(pl.Float64)) - START                          # seconds since the period's start
days_before = pl.business_day_count(pl.lit(BASE), local.dt.date(), holidays=HOLIDAYS)  # 1
active_t = days_before.cast(pl.Float64) * LEN + pl.when(open_day).then(seconds_in.clip(0, LEN)).otherwise(0.0)  # 3

# 4. In the query, one row at a time, and in time order.
prepared = (
    pl.scan_parquet("ticks.parquet")
    .sort("ts", maintain_order=True)
    .with_columns(local=local, open_day=open_day, active_t=active_t,
                  in_period=open_day & (seconds_in > 0) & (seconds_in <= LEN))
)
ticks = prepared.collect()

# The clock at each period's end and at the next period's start, across an evening, a weekend and a holiday.
day = ticks.with_columns(hm=pl.col("local").dt.strftime("%H:%M")).filter(pl.col("open_day"))
ends, starts = day.filter(pl.col("hm") == "12:00"), day.filter(pl.col("hm") == "10:00")
for i in range(ends.height - 1):
    before, after = ends.row(i, named=True), starts.row(i + 1, named=True)
    print(f"{before['local']:%a %d %b} 12:00 -> {after['local']:%a %d %b} 10:00: "
          f"{before['active_t']:.0f} and {after['active_t']:.0f}")
steps = ticks["active_t"].diff().drop_nulls()
print(f"between two rows the clock moves from {steps.min():.0f} to {steps.max():.0f} seconds, and never back")
```

```text
Thu 11 Jan 12:00 -> Fri 12 Jan 10:00: 45136800 and 45136800
Fri 12 Jan 12:00 -> Tue 16 Jan 10:00: 45144000 and 45144000
Tue 16 Jan 12:00 -> Wed 17 Jan 10:00: 45151200 and 45151200
Wed 17 Jan 12:00 -> Thu 18 Jan 10:00: 45158400 and 45158400
Thu 18 Jan 12:00 -> Fri 19 Jan 10:00: 45165600 and 45165600
between two rows the clock moves from 0 to 900 seconds, and never back
```

The clock has the same value at the end of each period and at the start of
the next. Between two rows it moves only inside a period, and not at all
across the weekend and the holiday, which sit between Friday's end and
Tuesday's start.

## Give the rows outside the period a weight of 0

**To stop the model learning outside the period, give those rows a
weight of 0** in a column, and name it in the spec's `weight`. The
clock alone does not stop it: a row outside the period has a clock value
and would be learned at that value, as a row at the period's end. The
row's weight is what holds it back. A row of weight 0 is predicted, but
the model learns nothing from it and it moves no clock: the next row
decays as if it were not there ([Hold a row
back](hold-a-row-back.md) compares it with the other ways).

1. **Make the weight in `with_columns`,** 1 on a row in the period and 0
   on every other. Close the period on its right: a row at its end is in,
   and a row at its start is out, as the period `(start, end]`. The
   recipe's `seconds_in > 0` and `seconds_in <= LEN` say it. [Choose the
   period's edges](#choose-the-periods-edges) says why a window feature
   needs that edge.
2. **Name the column in the spec's `weight`, and the clock in `clock`.**
   The spec takes `half_life` in clock units, here active seconds, and
   `gap_cap`, which a clock requires. [Choose the half-life in active
   units](#choose-the-half-life-in-active-units) says what to give.
3. **Fit the stream,** with `.rheon.fit_predict` on the query.

This code fits `ewridge` on the query, with a half-life of five active
hours, and a second fit with no weight, beside it. It reads the
coefficients each fit ends on, and checks that a row outside the period
is predicted from the coefficients the period left:

```python
# 1. A weight of 1 in the period, and 0 outside it.
learned = prepared.with_columns(w=pl.when(pl.col("in_period")).then(1.0).otherwise(0.0))

# 2. The clock, the half-life in active seconds, and the weight.
common = dict(targets=["y"], features=["x0", "x1"], clock="active_t", half_life=5 * 3600.0,
              gap_cap=float(LEN), min_weight=10.0, coef_every=0)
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
that relation and the one outside, as it learned the rows outside too. Each row outside the period is predicted from
the coefficients of the last row learned, to the last digit. The
prediction is made before the row's own update, as any row's is, and a row
of weight 0 has no update.

## Read what the model keeps across the off hours

**Nothing the model keeps moves outside the period.** The clock stands
still there, so the weight behind the fit, `weight_sum`, decays by
nothing, and a row of weight 0 adds nothing to it. `weight_sum` on a row
is the weight accumulated before the row's own update and before its own
decay. So it reads the same on every row from the one after the period's
last learned row to the next period's first learned row, a night or a
weekend on: that row's own step of the clock has not been taken when it
reads. This code reads `weight_sum` across the weekend and the holiday,
from Friday's 12:15 to Tuesday's first learned row, at 10:15:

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

## Choose the half-life in active units

**Give `half_life` in active seconds, the clock's unit.** A half-life of
`5 * 3600.0` is five active hours: a row's weight halves once five hours
of the periods have passed since it. With a period of two hours a day,
that is two and a half trading days, whatever is between them. For a
half-life of `d` trading days, give `d * LEN`. The ways to say how fast
the model forgets on this clock are the ways on any other numeric clock:

- **`lam`,** in place of `half_life`: the weight a row keeps for each
  active second.
- **`window_size`,** the span the model keeps, in active seconds, which
  cuts the rows older than it. With `half_life=float("inf")` the rows in
  it count evenly. [Forget rows past a
  window](forget-rows-past-a-window.md) has the weights at the window's
  edge.

[Choose a ridge and a half-life](choose-a-ridge-and-half-life.md) has the
choice of the number itself, which is the same as on any clock.

## Choose the period's edges

**Learn on the period `(start, end]`: a row at the start is out, and a
row at its end is in.** Rows with the same clock value are one instant,
and a window reads an instant whole, as Polars' `rolling_*_by` does: a
row's window holds every row of its instant, including the rows after it
in the frame. An active-time clock makes one instant span the off hours,
since every row from a period's end to the next period's start has the
same clock value. A period must not put a learned row at the start of an
instant that holds earlier rows that are not learned. Under `[start,
end)`, Friday's 10:00 row would be learned, at the clock value of
Thursday's end. It would share an instant with Thursday's 12:00 row and
every row up to it, and a window feature on those rows would read Friday
10:00's value 22 hours early, a look-ahead.

Under `(start, end]` the first row learned on a day is 15 minutes after
the start, at a clock value after the previous day's end. The instant at a
day's end holds that day's last learned row, at the period's end, first,
and after it only rows with no weight. So no row of any instant reads a
later row. [Check that no row reads a later row](#check-that-no-row-reads-a-later-row)
runs the test.

The row at the start has the clock of the start, which is where the last
period ended, and it is predicted and not learned. The edges are those of
the seconds you take: the recipe reads the wall clock to the second, so
rows within the same second share a clock value.

## Keep the clock's checks quiet

**Equal clock values are not a step back.** Rows outside the period all
stand at the clock of the period's end, one after another, so the clock
repeats a value. Two rows with the same clock value are zero apart, and
the bank refuses only a row whose clock is less than the last one's.
Rows of weight 0 take no part in the checks anyway: they count in no
clock and in no step-back rule. So `on_step_back` never has a row to
refuse here. It still refuses a row that is *late*. If the rows are not
in time order, a row from earlier in the period reads a smaller clock
than the one before it, so sort the query by `ts` as the recipe does
([Put the rows in clock order](put-rows-in-clock-order.md)).

**`gap_cap` does not apply on this clock,** when it is set at `LEN`. It
caps the step between two rows the model learns, and the longest step in
the recipe is 900 seconds, the spacing of its rows, against a cap of
7,200. A step from one period's last learned row to the next period's
first is the time left to the period's end plus the time into the next,
and no more. A trading day with no row at all, such as an outage, adds
the period's length to the next step. That step may reach the cap, and
then it ages the fit by `gap_cap` and no more, as a gap in any stream does
([Handle sessions, gaps and steps
back](handle-sessions-gaps-and-steps-back.md)).

## Make window features on the same clock

**Window features on the same clock read active time too.** The window
operators of [Make features that look back over the
stream](make-window-features.md) take the clock the same way. They read
every row, a row of weight 0 included, since a weight belongs to a model
and the operators take none. **To keep the rows outside the period out of
a window, make their input null,** with `pl.when(in_period).then(...)`: an
operator skips a row with no value, and at a row with no value it gives
the window as it stands. This code makes an `ewm_mean` of `x0` over the
rows in the period, with the same half-life, and reads it against
Polars' `ewm_mean_by` over the rows in the period alone:

```python
# An EW mean of x0 over the rows in the period, on the clock of active time.
def window_level(frame):
    return frame.rheon.with_windows(
        level=rp.ops.ewm_mean(pl.when(pl.col("in_period")).then(pl.col("x0")), half_life=5 * 3600.0),
        clock="active_t", gap_cap=float(LEN),
    ).collect()

level = window_level(learned)

# From Friday 12:00 to Tuesday 10:00 the period's last learned row is the only one in the stretch, and the mean does not move.
quiet = level.filter(pl.col("local") >= pl.datetime(2024, 1, 12, 12, 0, time_zone=ZONE),
                     pl.col("local") <= pl.datetime(2024, 1, 16, 10, 0, time_zone=ZONE))
print(f"{quiet.height} rows from Fri 12:00 to Tue 10:00 read {quiet['level'].n_unique()} value")

# On the rows in the period, Polars' ewm_mean_by, with the same half-life, on the same clock.
inside_rows = level.filter(pl.col("in_period")).with_columns(
    when=pl.from_epoch(pl.col("active_t").cast(pl.Int64), time_unit="s"))
expected = inside_rows.select(pl.col("x0").ewm_mean_by("when", half_life="5h"))["x0"]
print(f"{inside_rows.height} rows in the period; largest gap from ewm_mean_by: "
      f"{(inside_rows['level'] - expected).abs().max():.1e}")
```

```text
125 rows from Fri 12:00 to Tue 10:00 read 1 value
48 rows in the period; largest gap from ewm_mean_by: 4.4e-16
```

The mean reads the periods only. The rows outside them neither enter it
nor age it, and a mean of the rows in the period equals Polars' on those
rows alone.

## Check that no row reads a later row

**Change a row, and check that no row before it moves.** A row's
prediction and its window feature are made from the rows up to it, so a
change to one row's values leaves every earlier row's output as it was.
This code changes Friday's first learned row, at 10:15, in a copy: its
`x0` and its target. It runs the model and the window again, and compares
the rows before it. It then runs the same test with the period closed on
its left, `[start, end)`, which this page does not use:

```python
# A copy with Friday 10:15's x0 and target changed, and the rows before that row, in both runs.
first_of_friday = pl.col("local") == pl.datetime(2024, 1, 12, 10, 15, time_zone=ZONE)
changed = learned.with_columns(x0=pl.when(first_of_friday).then(100.0).otherwise(pl.col("x0")),
                               y=pl.when(first_of_friday).then(-100.0).otherwise(pl.col("y")))
earlier = pl.col("local") < pl.datetime(2024, 1, 12, 10, 15, time_zone=ZONE)

# The model, the window and the number of earlier rows, in the run and in the changed copy.
fit_changed = changed.rheon.fit_predict([in_hours]).collect()
level_changed = window_level(changed)
same_fit = fit.filter(earlier)["in_hours"].equals(fit_changed.filter(earlier)["in_hours"])
same_level = level.filter(earlier)["level"].equals(level_changed.filter(earlier)["level"])
print(f"{fit.filter(earlier).height} rows before Fri 10:15: model output unchanged {same_fit}, window level unchanged {same_level}")

# The same test, with the period closed on its left: Friday's 10:00 row is learned, and changed.
left = prepared.with_columns(in_period=pl.col("open_day") & (seconds_in >= 0) & (seconds_in < LEN))
first_left = pl.col("local") == pl.datetime(2024, 1, 12, 10, 0, time_zone=ZONE)
left_changed = left.with_columns(x0=pl.when(first_left).then(100.0).otherwise(pl.col("x0")))
before = pl.col("local") < pl.datetime(2024, 1, 12, 10, 0, time_zone=ZONE)
level_left, level_left_changed = window_level(left), window_level(left_changed)
moved = (level_left.filter(before)["level"] != level_left_changed.filter(before)["level"]).sum()
print(f"closed on the left: {moved} rows before Fri 10:00 read a window that moved")
```

```text
42 rows before Fri 10:15: model output unchanged True, window level unchanged True
closed on the left: 25 rows before Fri 10:00 read a window that moved
```

With the period closed on its right, the 42 rows before the changed row
read the same model output and the same window level, whatever the
changed row holds. Closed on its left, the window level of 25 rows moves:
Thursday's 12:00 row and the rows after it, to Friday's 09:45, each read
the value of Friday's 10:00 row.

## Know what `min_weight` sees

**`min_weight` is compared with `weight_sum`, so it counts active
time.** A prediction is withheld while `weight_sum` is under `min_weight`.
Outside the period `weight_sum` stands still, so a row outside it is
withheld only if the last row learned was. A night or a weekend never
takes the fit under the floor, since the weight one period leaves is the
weight the next starts from. The recipe sets `min_weight=10.0`. This code
counts the rows withheld each day:

```python
# The rows the fit withheld, by day: the model is still short of weight on the first two days only.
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
the first to read a weight of 10. From there the fit is above the floor, and a
night or a weekend does not lower it, since a row outside the period
adds no weight and takes no step.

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
age = learned_rows["active_t"][-1] - learned_rows["active_t"]
by_hand = (0.5 ** (age / (5 * 3600.0))).sum()
print(f"weight_sum on the last row: {in_hours_rows['weight_sum'][-1]:.6f}; by hand {by_hand:.6f}")
```

```text
weight_sum on the last row: 23.794717; by hand 23.794717
```

| what you see | what it means | what to do |
|---|---|---|
| the coefficients move outside the period | the rows outside it have weight 1 | make the weight 0 where `in_period` is false, and name the column in `weight=` |
| a row outside the period has no prediction | the model has not yet learned enough weight to meet `min_weight`, or has learned nothing yet | wait for the periods to add the weight, or lower `min_weight`; [Decide when a model is ready](decide-when-a-model-is-ready.md) |
| a window feature on a row outside the period moves when a later row changes | a row learned at the start of the period shares an instant with the rows before it | learn on `(start, end]`, as [Choose the period's edges](#choose-the-periods-edges) says |
| a refusal for a step back | the rows are not in time order, so a clock value is lower than the one before it | sort the query by the timestamp before the bank |
| `active_t` moves on a weekend or a holiday | the day is open in the query's calendar | give the holiday in `HOLIDAYS`, in the count and in `is_business_day` |
| the trading day's number is off by one near midnight UTC | the date was taken in UTC, not in the exchange's zone | take the date after `dt.convert_time_zone(ZONE)`, as the recipe does |
| a period one hour off on some days of the year | the seconds were taken in UTC, not in the exchange's zone | take the hour, minute and second after `dt.convert_time_zone(ZONE)` |
| the same data gives a different clock in two chunks | the days were numbered by a rank over each chunk | number them with `business_day_count` from a fixed date, a column of the row alone |
