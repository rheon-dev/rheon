<!-- kind: how-to -->
# Learn only during fixed hours

Restrict model learning and time decay to fixed daily trading periods (such as 10:00–12:00 local exchange time) while still predicting every off-hours row without forgetting across evenings, weekends, or holidays. You build an active-time [clock](../GLOSSARY.md#time) with `rp.ops.active_time` in the [query](../GLOSSARY.md#the-model-bank-and-what-it-reads), assign zero weight outside the periods with `rp.ops.in_periods`, and specify decay in active hours.

| step | what it covers |
|---|---|
| [Build the active-time clock](#build-the-active-time-clock) | Construct a tie-free integer `Duration` clock with `rp.ops.active_time` and learn flag with `rp.ops.in_periods`. |
| [Learn only inside the periods](#learn-only-inside-the-periods) | Pass `weight=0` off hours, verify frozen predictions across weekends, and measure the tie-break offset. |
| [Configure decay, period edges, and gates](#configure-decay-period-edges-and-gates) | Choose active-time `half_life`/`window_size`, `closed` boundaries, `gap_cap`, and `min_weight`. |
| [Window features, midnight resume, and chunking](#window-features-midnight-resume-and-chunking) | Run `rp.ops` windows on active time, resume across midnight file cuts, and stream in chunks. |
| [Check the result](#check-the-result) | Verify zero lookahead, recompute `weight_sum` by hand, and troubleshoot common calendar issues. |

## Prerequisites

Make sure you have the library, a timestamped stream, and your trading schedule ready:

- rheon installed with Polars, plus NumPy for the self-contained recipe data.
- A timestamp column (`ts` here) in UTC or any time zone, sorted in time order ([Put rows in clock order](put-rows-in-clock-order.md)).
- Your exchange schedule: daily `(start, end)` pairs in local time, the exchange `time_zone`, and weekday `holidays`. The recipes use `10:00–12:00` in `America/New_York` with one holiday (`2024-01-15`). Both `active_time` and `in_periods` support multiple periods per day, overnight periods crossing midnight, date-varying schedules, special days, `week_mask`, and exact elapsed time on daylight-saving transition days ([`active_time` reference](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.active_time)).

## Build the active-time clock

A model forgets as its [clock](../GLOSSARY.md#time) advances. **To freeze elapsed time outside trading hours, build an active-time clock with `rp.ops.active_time`.** It returns an integer `Duration` counting real nanoseconds inside your schedule's periods up to each row. Inside periods it tracks wall time, while across evenings, weekends, and holidays it pauses.

**`active_time` adds 1 nanosecond per real millisecond to break ties cleanly across off hours.** Without a tie-break, every row between one day's close and the next day's open would share one clock value, collapsing a 22-hour night into a single instant. That tie would cause window features to read the next morning's rows under default `ties="instant"` and prevent resuming window runs across midnight file cuts. Adding 1 ns/ms keeps rows separated whenever they are at least 1 ms apart, advancing active time by one part in a million (`79` ms across a 22-hour night).

1. **Define the schedule once** in a dictionary shared by both calls: `periods` as `(start, end)` `datetime.time` pairs, `time_zone` as a Polars zone string, and `holidays` as dates (`week_mask` defaults to Monday–Friday).
2. **Build the clock with `rp.ops.active_time("ts", **HOURS)`.** Keep it as an integer `Duration` so every nanosecond stays exact. Casting to a float near `4.5e7` seconds loses nanosecond resolution (`~7.5e-9` s step size) and reintroduces ties.
3. **Build the period flag with `rp.ops.in_periods("ts", **HOURS)`** to create a `Boolean` learn mask.
4. **Evaluate both per row inside `with_columns`.** Both are stateless per-row Polars expressions whose zero point depends solely on the schedule arguments, so every chunk and every separate run assigns identical values.

This recipe generates 9 days of 15-minute observations from `08:00` to `16:00` New York time starting Thursday 11 January 2024 (spanning a weekend, Monday holiday 15 January, and 6 trading days). The planted target follows `1.5·x0 − 0.5·x1` inside the period and `−1.0·x0 + 0.5·x1` outside it so any off-hours learning shows up immediately:

<details>
<summary>Generate synthetic input data (<code>ticks.parquet</code>)</summary>

```python
from datetime import date, datetime, time, timedelta

import numpy as np
import polars as pl

# Define the trading window (10:00-12:00 New York time) and weekday holiday once.
HOURS = dict(periods=[(time(10), time(12))], time_zone="America/New_York", holidays=[date(2024, 1, 15)])
ZONE = HOURS["time_zone"]

# Generate 9 days of 15-minute timestamps (08:00-16:00 local time) converted to UTC.
rng = np.random.default_rng(11)
local_times = [datetime(2024, 1, 11 + day, 8, 0) + timedelta(minutes=15 * k) for day in range(9) for k in range(33)]
n = len(local_times)
x0, x1 = rng.normal(size=n), rng.normal(size=n)
ts = pl.Series(local_times).dt.replace_time_zone(ZONE).dt.convert_time_zone("UTC")

# Plant distinct linear relationships inside (10:00, 12:00] vs. outside the period.
inside = np.array([t.weekday() < 5 and t.date() not in HOURS["holidays"] and 10 * 60 < t.hour * 60 + t.minute <= 12 * 60 for t in local_times])
y = np.where(inside, 1.5 * x0 - 0.5 * x1, -1.0 * x0 + 0.5 * x1) + rng.normal(0.0, 0.3, n)
pl.DataFrame({"ts": ts, "x0": x0, "x1": x1, "y": y}).write_parquet("ticks.parquet")
```

</details>

```python
from datetime import date, time, timedelta

import polars as pl
from rheon import polars as rp

# 1. Define the schedule once and build the active-time clock and boolean learn mask.
HOURS = dict(periods=[(time(10), time(12))], time_zone="America/New_York", holidays=[date(2024, 1, 15)])
ZONE = HOURS["time_zone"]
clock = rp.ops.active_time("ts", **HOURS)
in_period = rp.ops.in_periods("ts", **HOURS)

# 2. Subtract the 1 ns/ms tie-break to inspect pure active seconds.
active_t = (clock.dt.total_nanoseconds() - pl.col("ts").dt.epoch("ms")).cast(pl.Float64) / 1e9

# 3. Evaluate both columns lazily in time order.
prepared = (
    pl.scan_parquet("ticks.parquet")
    .sort("ts", maintain_order=True)
    .with_columns(local=pl.col("ts").dt.convert_time_zone(ZONE), clock=clock, in_period=in_period, active_t=active_t)
)
ticks = prepared.collect()

# Inspect pure active time and tie-broken clock steps across nights, weekend, and holiday.
open_days = ticks.with_columns(hm=pl.col("local").dt.strftime("%H:%M")).filter(
    pl.col("local").dt.date().dt.is_business_day(holidays=HOURS["holidays"]))
ends, starts = open_days.filter(pl.col("hm") == "12:00"), open_days.filter(pl.col("hm") == "10:00")
for i in range(ends.height - 1):
    before, after = ends.row(i, named=True), starts.row(i + 1, named=True)
    print(f"{before['local']:%a %d %b} 12:00 -> {after['local']:%a %d %b} 10:00: active seconds "
          f"{before['active_t']:.0f} and {after['active_t']:.0f}; the clock moves {(after['clock'] - before['clock']).total_seconds() * 1000:.1f} ms")
steps = ticks["clock"].diff().drop_nulls()
print(f"the clock's smallest step is {steps.min()}, its largest {steps.max()}; it never ties: {(steps > timedelta(0)).all()}")
```

```text
Thu 11 Jan 12:00 -> Fri 12 Jan 10:00: active seconds 101491200 and 101491200; the clock moves 79.2 ms
Fri 12 Jan 12:00 -> Tue 16 Jan 10:00: active seconds 101498400 and 101498400; the clock moves 338.4 ms
Tue 16 Jan 12:00 -> Wed 17 Jan 10:00: active seconds 101505600 and 101505600; the clock moves 79.2 ms
Wed 17 Jan 12:00 -> Thu 18 Jan 10:00: active seconds 101512800 and 101512800; the clock moves 79.2 ms
Thu 18 Jan 12:00 -> Fri 19 Jan 10:00: active seconds 101520000 and 101520000; the clock moves 79.2 ms
the clock's smallest step is 0:00:00.000900, its largest 0:15:00.000900; it never ties: True
```

Pure active time stays identical from each close to the next open, while the tie-broken clock nudges forward by `79.2 ms` overnight and `338.4 ms` across the 3-day weekend plus holiday. Its smallest step (`900 µs` across two 15-minute off-hours rows) stays strictly positive, so no two timestamps tie.

## Learn only inside the periods

**Assign weight `0` to every row outside the trading period so the model predicts it without learning or advancing its clock.** An active-time clock alone does not block off-hours learning, because off-hours rows still carry valid clock values. Setting `weight="w"` with `0.0` outside the periods predicts those rows while holding both model parameters and clock state completely frozen ([Hold a row back](hold-a-row-back.md)).

1. **Cast `in_period` to `Float64`** (`1.0` inside `(start, end]`, `0.0` outside — see [Period edges](#period-edges)).
2. **Pass `clock="clock"` and `weight="w"` to the spec,** with `half_life` and `gap_cap` expressed as active-time durations.
3. **Stream the query through `.rheon.fit_predict`.**

This recipe compares `in_hours` (weighted by `w`) against `always` (unweighted) at a 5-hour active half-life, then checks that every off-hours prediction matches the frozen end-of-period coefficients:

```python
# 1. Build the 1.0 / 0.0 learn weight from in_period.
learned = prepared.with_columns(w=pl.col("in_period").cast(pl.Float64))

# 2. Configure an active-hours model beside an always-learning baseline.
common = dict(targets=["y"], features=["x0", "x1"], clock="clock", half_life="5h", gap_cap="2h",
              min_weight=10.0, coef_every=0)
in_hours = rp.spec.ewridge("in_hours", weight="w", **common)
always = rp.spec.ewridge("always", **common)                             # baseline learning every row

# 3. Fit both specs lazily and compare their final coefficients.
fit = learned.rheon.fit_predict([in_hours, always]).collect()
for name in ("in_hours", "always"):
    intercept, b0, b1 = fit[name].struct.field("coef").drop_nulls()[-1]
    print(f"{name:>8}: y = {intercept:+.2f} {b0:+.2f} * x0 {b1:+.2f} * x1")

# Verify off-hours predictions match the last learned coefficients exactly.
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

`in_hours` recovers the planted in-period slopes (`1.5` and `-0.5`), while `always` mixes in the opposite off-hours regime. Every off-hours row is predicted from the last learned coefficients with `0.0e+00` error.

### What persists across off hours

**Model state and `weight_sum` remain completely stationary outside the period.** Zero-weight rows neither advance the clock nor contribute weight. Because `weight_sum` is always recorded before a row's own decay and learning step, it stays identical from Friday `12:15` all the way to Tuesday's first learned row at `10:15`:

```python
# Check weight_sum from Friday 12:00 through the entire weekend and holiday to Tuesday 10:15.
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

### Measure the tie-break offset

**Compare the tie-broken `Duration` clock against pure floating-point active seconds to see how tiny the 1 ns/ms offset is.** Do not use the raw float clock for window features (it ties across off hours), only as a reference check:

```python
# Fit the same model on pure floating-point active seconds (no tie-break) as a reference.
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

At a 5-hour half-life, the 79.2 ms overnight nudge shifts `weight_sum` by at most `1.3` parts in `100,000` (`1.3e-05` relatively) and predictions by under `5e-6` (`4.6e-06` on scale `4.0`)—far below ordinary estimation noise.

## Configure decay, period edges, and gates

Because `active_time` returns a `Duration` measured in active hours, every duration parameter on the spec is automatically interpreted in active time.

### Half-life and window size

**Pass `half_life` (and optional `window_size`) as active-time durations.** With a 2-hour daily period, `half_life="5h"` equals `2.5` trading days regardless of weekends or holidays. For `d` trading days, pass `d * 2` hours.

- **`window_size`** sets a hard active-time cutoff (for example `"5h"`). Pairing it with `half_life=float("inf")` weighs every row inside that active span evenly ([Forget rows past a window](forget-rows-past-a-window.md)).
- **`lam`** is refused on a `Duration` clock. Specify `half_life` instead. See [Choose a ridge and a half-life](choose-a-ridge-and-half-life.md) for selecting the decay horizon.

### Period edges

**By default, `in_periods` uses `closed="right"`, matching `(start, end]`.** A row stamped at `12:00:00` is inside the period and one at `10:00:00` is outside, matching Polars' `rolling_*_by` convention. Pass `closed="left"` for `[start, end)`, `"both"`, or `"none"`. Local clock boundaries are evaluated to the nanosecond, so `12:00:00.000000001` is outside `(10:00, 12:00]`. `active_time` needs no `closed` parameter because a boundary instant has zero duration.

### Clock checks and gap caps

**Rows sorted by `ts` never step back on `active_time`.** Zero-weight rows do not participate in step-back checks, and active time rises strictly with `ts` across all learned rows, so `on_step_back` only fires on genuinely late rows ([Put rows in clock order](put-rows-in-clock-order.md)).

**Set `gap_cap` to at least the period length (here `"2h"`) so normal inter-period jumps are never clipped.** The active-time gap from one day's last learned row to the next day's first learned row is simply the remaining minutes of the first period plus the elapsed minutes into the next. If a whole trading day experiences an outage with zero rows, the next active step reaches `gap_cap` and decays by at most `gap_cap` ([Handle sessions, gaps and steps back](handle-sessions-gaps-and-steps-back.md)).

### Readiness and `min_weight`

**`min_weight` compares against `weight_sum`, so warm-up accumulates strictly across active hours.** Once `weight_sum` passes `min_weight`, overnight and weekend pauses never pull the model back below the gate because zero-weight rows neither decay nor add weight. With `min_weight=10.0`, Thursday's 8 learned rows stay below `10`, and the gate opens at Friday `11:30`:

```python
# Count withheld rows per calendar day under min_weight=10.0.
withheld = (fit.with_columns(day=pl.col("local").dt.date(), pred=pl.col("in_hours").struct.field("pred_y"))
            .group_by("day", maintain_order=True).agg(rows=pl.col("pred").is_null().sum()))
by_day = {f"{day:%a %d %b}": rows for day, rows in withheld.iter_rows() if rows}
print(f"rows withheld below min_weight: {by_day}; none on the other {withheld.height - len(by_day)} days")
```

```text
rows withheld below min_weight: {'Thu 11 Jan': 33, 'Fri 12 Jan': 14}; none on the other 7 days
```

## Window features, midnight resume, and chunking

The tie-free `Duration` clock works seamlessly with `rp.ops` window operators, saved window states cut at midnight, and chunked execution.

### Window features on active time

**Pass `clock="clock"` to `.rheon.with_windows` so window spans count active time only.** A `"1h"` window spans one active hour and ignores overnight gaps ([Make features that look back over the stream](make-window-features.md)). Window operators read every non-null row (they do not take a model's `weight=` column), so mask off-hours values with `pl.when(in_period).then(...)` whenever a window should include only in-period observations. Because `active_time` never ties across off hours, no row reads a subsequent off-hours row—even under the default `ties="instant"` (for streams with genuinely simultaneous timestamps, see [Control tied timestamps with `ties`](make-window-features.md#control-tied-timestamps-with-ties)).

This recipe computes a 1-hour active-time `rolling_max` over all rows and a 5-hour `ewm_mean` over in-period rows only, then spikes Friday `09:45` to `1000.0` to prove no row before `09:45` changes:

```python
# Compute an all-rows active-time rolling_max and an in-period-only ewm_mean.
features = dict(
    peak=rp.ops.rolling_max("x0", window_size="1h"),
    level=rp.ops.ewm_mean(pl.when(pl.col("in_period")).then(pl.col("x0")), half_life="5h"),
    clock="clock", gap_cap="2h",
)
windows = ticks.rheon.with_windows(**features)

# Spike Friday 09:45 to 1000.0 and confirm all 40 preceding rows stay identical.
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

### Resume a window run at midnight

**Split daily files at midnight and resume `.rheon.with_windows` cleanly with `save_state` and `load_state`.** A resumed window run requires the next file to start strictly after the saved state's last clock value ([Resume a window run](resume-a-window-run.md)). Because `active_time`'s tie-break advances across midnight, Friday's first row always has a strictly larger clock than Thursday's last row:

```python
# Split the stream at midnight after Thursday, save window state, and resume on the rest.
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

### Stream in chunks

**Chunk boundaries never affect the active-time clock or model outputs.** Because `active_time` and `in_periods` depend only on each row's timestamp and the schedule arguments, splitting a stream mid-weekend produces bit-for-bit identical results:

```python
# Split the stream at row 100 (Sunday 08:00, outside the period) and compare with one pass.
bank = rp.ModelBank([in_hours])
rows = learned.collect()
two_chunks = pl.concat([bank.fit_predict(rows.head(100)), bank.fit_predict(rows.slice(100))])
print(f"cut after {rows['local'][99]:%a %H:%M}; two chunks equal one run: {two_chunks['in_hours'].equals(fit['in_hours'])}")
```

```text
cut after Sun 08:00; two chunks equal one run: True
```

## Key parameters

Define your exchange schedule and align model decay, gating, and period edges with these parameters:

| parameter | default | effect |
|---|---|---|
| `periods` (`active_time`, `in_periods`) | required | List of daily `(start, end)` `datetime.time` pairs (or date-keyed schedule dict) defining open trading hours. |
| `time_zone` (`active_time`, `in_periods`) | required | IANA time zone (such as `"America/New_York"`) applied before checking periods so DST transitions stay exact. |
| `holidays` / `week_mask` / `special_days` | `()` / Mon–Fri / `None` | Calendar exclusions, open weekdays, and half-day or special-date period overrides shared across both calls. |
| `closed` (`in_periods`) | `"right"` | Boundary inclusion rule: `"right"` matches `(start, end]`, `"left"` matches `[start, end)`, `"both"`, or `"none"`. |
| `weight` (spec) | `None` (unit weight) | Pass `in_period.cast(pl.Float64)` so off-hours rows (`0.0`) still receive predictions without learning or advancing the clock. |
| `half_life` / `gap_cap` (spec & windows) | required / required | Active-time `Duration` values; set `gap_cap` to at least one full period length so normal inter-day jumps are not clipped. |

## Check the result

Verify both causality (mutating a future row changes zero preceding model or window outputs) and exact decay math (recomputing the final `weight_sum` by hand).

Mutate Friday's first learned row (`10:15`) and confirm every preceding prediction and window feature stays unchanged:

```python
# Perturb Friday 10:15's feature and target, then check every preceding row in both outputs.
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

Next, recompute the final row's `weight_sum` by summing `0.5 ** (age / 5h)` over all learned rows (`w == 1.0`):

```python
# Recompute the final row's weight_sum by decaying each learned row to the last learned clock.
learned_rows = in_hours_rows.filter(pl.col("w") == 1.0)
age = (learned_rows["clock"][-1] - learned_rows["clock"]).dt.total_seconds(fractional=True)
by_hand = (0.5 ** (age / (5 * 3600.0))).sum()
print(f"weight_sum on the last row: {in_hours_rows['weight_sum'][-1]:.6f}; by hand {by_hand:.6f}")
```

```text
weight_sum on the last row: 23.794537; by hand 23.794537
```

Use this checklist to diagnose calendar or active-time issues:

| what you see | what it means | what to do |
|---|---|---|
| coefficients move outside the period | off-hours rows carry weight `1` | cast `in_period` to `Float64` (`0.0` outside) and pass it as `weight=` |
| off-hours rows emit null predictions | `weight_sum` has not yet reached `min_weight` | wait for active periods to accumulate weight, or lower `min_weight` ([Decide when a model is ready](decide-when-a-model-is-ready.md)) |
| off-hours window feature shifts when a later row changes, or midnight resume fails | clock tied across off hours (missing tie-break) | use `rp.ops.active_time` directly and check that all clock steps are strictly positive |
| ties return despite using `active_time` | clock was cast to a float, rounding away the 1 ns/ms tie-break | keep `active_time`'s integer `Duration` dtype |
| step-back refusal error | input rows are not in timestamp order | sort the query by `ts` before the bank |
| clock advances on weekends or holidays | those days are marked open in your calendar | pass weekday closures in `holidays` and open weekdays in `week_mask` to both calls |
| period shifts by 1 hour around DST changes | periods were evaluated in UTC instead of exchange local time | set `time_zone` to the exchange zone (for example `"America/New_York"`) |
| clock or flag differs across runs or chunks | different schedule arguments were passed | share one schedule mapping across every `active_time` and `in_periods` call |

For step-decay or resets at day boundaries on a wall clock, use `session` and `session_gap` in [Handle sessions, gaps and steps back](handle-sessions-gaps-and-steps-back.md). To skip arbitrary rows by condition instead of a schedule, see [Hold a row back](hold-a-row-back.md).

## Next steps

Extend this workflow with these related guides and references:

- [Handle sessions, gaps and steps back](handle-sessions-gaps-and-steps-back.md) — combine `gap_cap`, `session_gap`, and `on_step_back` policies on wall clocks.
- [Hold a row back](hold-a-row-back.md) — predict arbitrary rows without learning using zero row weights.
- [Resume a window run](resume-a-window-run.md) — persist and reload `.rheon.with_windows` state across daily file cuts.
- [Time and decay](../explanation/time-and-decay.md) — how clocks, half-lives, and durations govern forgetting across gaps.
