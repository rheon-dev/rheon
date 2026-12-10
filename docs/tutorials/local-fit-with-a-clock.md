<!-- kind: tutorial -->
# Follow a local fit through a day

Fit a time-decayed regression that tracks a drifting relationship across a trading day, then handle an abrupt overnight regime shift cleanly. You will stream two simulated days of market data through rheon and watch exponential decay track a rising slope during day 1. Then you will add a session reset to keep stale day-1 weights from dragging on day 2.

To run the code, install rheon with Polars and NumPy via `pip install "rheon[polars,numpy]"`. Run all four steps in the same Python process inside a writable directory.

Three core terms drive the workflow:

- A **[spec](../GLOSSARY.md#the-model-bank-and-what-it-reads)** defines one model: its model family, input columns, and time-decay behavior.
- A **[model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads)** fits one model per spec over a [stream](../GLOSSARY.md#the-model-bank-and-what-it-reads) (input rows in order) in a single pass.
- A **[query](../GLOSSARY.md#the-model-bank-and-what-it-reads)** is a lazy Polars pipeline that runs only when you request its output.

## 1. Make up two trading days

Generate two trading days of one stock's returns (`ret`) and a feature (`flow`), sampled once per second from 09:30 to 16:00. Store the planted slope in `true_coef` so you can compare the fitted slope against ground truth. On day 1 it ramps smoothly from `0.2` to `0.8`, then shifts overnight to a flat `−0.4` across day 2. Write both days to a Parquet file:

```python
from datetime import datetime, time

import numpy as np
import polars as pl

from rheon import polars as rp

# Generate two trading days (09:30 to 16:00, 1 row/s) with a day-1 ramp and a day-2 shift.
rng = np.random.default_rng(1)
days = []
for day, (opening, closing) in [(2, (0.2, 0.8)), (3, (-0.4, -0.4))]:   # true slope at open and close
    ts = pl.datetime_range(datetime(2024, 1, day, 9, 30), datetime(2024, 1, day, 16), "1s",
                           closed="left", eager=True)
    flow = rng.standard_normal(len(ts))
    true_coef = np.linspace(opening, closing, len(ts))
    days.append(pl.DataFrame({
        "ts": ts,
        "day": ts.dt.date(),                       # session identifier that changes each trading day
        "flow": flow,
        "true_coef": true_coef,                    # planted slope for comparison with fitted values
        "ret": true_coef * flow + rng.standard_normal(len(ts)),
    }))
pl.concat(days).write_parquet("two_days.parquet")

# Print row counts and timestamp bounds for each trading day.
spans = pl.scan_parquet("two_days.parquet").group_by("day").agg(
    rows=pl.len(), first=pl.col("ts").min(), last=pl.col("ts").max()
).sort("day").collect()
for day, rows, first, last in spans.iter_rows():
    print(f"{day}: {rows} rows, {first:%H:%M:%S} to {last:%H:%M:%S}")
```

```text
2024-01-02: 23400 rows, 09:30:00 to 15:59:59
2024-01-03: 23400 rows, 09:30:00 to 15:59:59
```

## 2. Fit a regression that follows the recent rows

Configure `rheon.spec.ewridge` with three time settings so the fit tracks recent data along the timestamp [clock](../GLOSSARY.md#time) `ts`:

- `half_life="10m"` halves each row's weight every ten minutes of elapsed `ts`, keeping the fit local to recent tens of minutes.
- `gap_cap="5m"` (required whenever a clock is set) caps any single step's decay at five minutes, so an overnight gap ages the model by at most five minutes.
- `coef_every=0` writes the current fitted coefficients on every row (after learning that row, from the latest solve).

Run the spec over both days in a lazy query. The bank appends one [output column](../GLOSSARY.md#what-a-bank-writes) named `local` holding named [fields](../GLOSSARY.md#what-a-bank-writes), and `.rheon.unnest` expands those fields into regular columns. Sample day 1 hourly from 10:30 onward:

```python
local = rp.spec.ewridge(
    "local", targets=["ret"], features=["flow"],
    clock="ts",                                    # timestamp clock measuring elapsed time
    half_life="10m",                               # halve row weights every 10 minutes
    gap_cap="5m",                                  # cap single-step decay at 5 minutes
    coef_every=0,                                  # emit fitted coefficients on every row
)
fitted = (
    pl.scan_parquet("two_days.parquet")            # scan both days lazily
    .rheon.fit_predict([local])                   # append the "local" output column
    .rheon.unnest([local])                        # unpack fields (slope on flow becomes coef_ret_flow)
    .collect()                                     # execute the query
)

# Inspect day-1 fitted slopes hourly from 10:30 onward.
first_day = fitted.filter(pl.col("day") == pl.date(2024, 1, 2), pl.col("ts").dt.time().is_in(
    [time(hour, 30) for hour in range(10, 16)]))
for ts, true, fit, weight in first_day.select("ts", "true_coef", "coef_ret_flow", "weight_sum").iter_rows():
    print(f"{ts:%H:%M}   true {true:5.2f}   fitted {fit:5.2f}   weight_sum {weight:4.0f}")
```

```text
10:30   true  0.29   fitted  0.29   weight_sum  853
11:30   true  0.38   fitted  0.40   weight_sum  866
12:30   true  0.48   fitted  0.47   weight_sum  866
13:30   true  0.57   fitted  0.53   weight_sum  866
14:30   true  0.66   fitted  0.64   weight_sum  866
15:30   true  0.75   fitted  0.73   weight_sum  866
```

The fitted slope tracks the rising ground truth closely throughout day 1. Meanwhile, `weight_sum` (the decayed weight backing each prediction) reaches its steady-state ceiling of about 866 rows as older observations fade out.

## 3. Read the fit at the next day's open

Inspect the same output across the first 30 minutes of day 2 to see how overnight carryover affects the slope:

```python
# Inspect the first 30 minutes of day 2 after the overnight slope shift.
open_times = [time(9, 30), time(9, 31), time(9, 35), time(9, 40), time(9, 50), time(10, 0)]
second_open = fitted.filter(pl.col("day") == pl.date(2024, 1, 3), pl.col("ts").dt.time().is_in(open_times))
for ts, true, fit, weight in second_open.select("ts", "true_coef", "coef_ret_flow", "weight_sum").iter_rows():
    print(f"{ts:%H:%M}   true {true:5.2f}   fitted {fit:5.2f}   weight_sum {weight:4.0f}")
```

```text
09:30   true -0.40   fitted  0.80   weight_sum  866
09:31   true -0.40   fitted  0.70   weight_sum  630
09:35   true -0.40   fitted  0.36   weight_sum  687
09:40   true -0.40   fitted  0.15   weight_sum  740
09:50   true -0.40   fitted -0.13   weight_sum  803
10:00   true -0.40   fitted -0.29   weight_sum  834
```

Day 2 opens at `0.80` (where day 1 closed) and still sits at `−0.29` thirty minutes later. Because `gap_cap="5m"` capped the overnight decay at five minutes, day 1's rows retain heavy weight well into day 2. By 09:31, `weight_sum` drops only from `866` to `630` (reflecting the capped five-minute overnight decay plus the first minute of day 2).

## 4. Start the fit over at each day's open

Mark daily boundaries with a [session](../GLOSSARY.md#time) column (`session="day"`) and set `session_gap="reset"`. Whenever `day` changes, the model discards its prior state and starts fresh. Compare the reset fit directly against the step 2 fit during the first 30 minutes of day 2:

```python
by_day = rp.spec.ewridge(
    "by_day", targets=["ret"], features=["flow"],
    clock="ts", half_life="10m", gap_cap="5m", coef_every=0,
    session="day",                                 # mark a new session whenever day changes
    session_gap="reset",                           # discard prior state at each session boundary
)
by_day_fitted = pl.scan_parquet("two_days.parquet").rheon.fit_predict([by_day]).rheon.unnest([by_day]).collect()   # fit both days with daily resets

# Compare the step 2 carryover fit against the daily reset fit at the day-2 open.
by_day_open = by_day_fitted.filter(pl.col("ts").is_in(second_open["ts"].implode()))
for ts, true, carried, reset, weight in zip(second_open["ts"], second_open["true_coef"], second_open["coef_ret_flow"],
                                            by_day_open["coef_ret_flow"], by_day_open["weight_sum"]):
    reset_text = "null" if reset is None else f"{reset:5.2f}"   # null on the first row after a reset
    print(f"{ts:%H:%M}   true {true:5.2f}   step 2 {carried:5.2f}   reset {reset_text:>5}   reset weight_sum {weight:4.0f}")
```

```text
09:30   true -0.40   step 2  0.80   reset  null   reset weight_sum    0
09:31   true -0.40   step 2  0.70   reset -0.45   reset weight_sum   58
09:35   true -0.40   step 2  0.36   reset -0.41   reset weight_sum  254
09:40   true -0.40   step 2  0.15   reset -0.32   reset weight_sum  433
09:50   true -0.40   step 2 -0.13   reset -0.32   reset weight_sum  650
10:00   true -0.40   step 2 -0.29   reset -0.40   reset weight_sum  758
```

At 09:30, the reset drops `weight_sum` to `0` and leaves the coefficient null on that single initial row. From 09:31 onward, every sampled estimate stays within `0.1` of the true `−0.4`, whereas the step 2 carryover fit is still positive ten minutes into the session. The trade-off is higher early-session variance because fewer rows back the estimate: `weight_sum` is `58` at 09:31 versus `630` for the step 2 fit in step 3.

Decayed `ewridge` is one way to track a moving slope. On a stream combining a smooth ramp, a brief outlier burst, and an abrupt regime jump, comparing undecayed `ewridge` (`half_life=inf`), finite-memory `ewridge`, `kalman`, and `huber` highlights each model's lag and robustness trade-off:

![Online slope tracking comparison across ewridge, kalman, and huber](../assets/drift-tracking-comparison.svg)

## Where to go next

Adapt this time-decayed workflow to your own stream using the guide that matches your goal:

| goal | guide |
|---|---|
| apply a fixed decay step at session boundaries instead of a full reset | [Handle sessions, gaps and steps back](../how-to/handle-sessions-gaps-and-steps-back.md) |
| fit one model per day and emit a summary row when each day closes | [Close groups and read each one's row](../how-to/close-groups.md) |
| choose a suitable half-life and ridge penalty | [Choose a ridge and a half-life](../how-to/choose-a-ridge-and-half-life.md) |
| guarantee clock order and handle `OrderNotGuaranteedWarning` | [Put rows in clock order](../how-to/put-rows-in-clock-order.md) |
| fit an independent model per stock or group | [Fit one model per group](../how-to/fit-one-model-per-group.md) |
| understand exponential decay, `gap_cap`, sessions, and hard windows | [Time and decay](../explanation/time-and-decay.md) |
| learn why early rows after a reset are withheld | [Warm-up and readiness](../explanation/warm-up-and-readiness.md) |
| stream a fit over Parquet files larger than memory | [Fit a model bank over parquet files in a query](stream-from-parquet.md) |
