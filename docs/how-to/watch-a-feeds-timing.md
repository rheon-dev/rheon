<!-- kind: how-to -->
# Watch a feed's timing

Monitor live market or telemetry feeds for rising latency, slowing arrivals, or frozen values—before stale rows corrupt a model—using `rp.ops.clock_lag`, `clock_drift`, `clock_step`, and `run_length` in `.rheon.with_windows`.

## Prerequisites

Prepare the library and a feed with arrival (and optional event) timestamps:

- rheon installed with Polars, plus NumPy for the self-contained recipe data.
- An arrival-timestamp column serving as the stream's [clock](../GLOSSARY.md#time), plus an event-timestamp column (such as exchange time) for latency tracking. Both columns must be temporal, or both numeric in matching units.
- Familiarity with `.rheon.with_windows` ([Make features that look back over the stream](make-window-features.md)).

## Make the timing columns

Each timing operator maintains per-group exponentially decayed sums along the arrival clock, halving observation weights every `half_life`.

1. **Track mean latency with `rp.ops.clock_lag(arrival, event, half_life=...)`** (in seconds on temporal clocks, or in clock units on numeric clocks).
2. **Track latency growth with `rp.ops.clock_drift(arrival, event, half_life=...)`:** the decayed slope of `arrival − event` against `arrival` (for example, `0.002` means lag grows by `2 ms/s`). This distinguishes steady network delay from an overloaded consumer falling progressively behind.
3. **Track arrival cadence with `rp.ops.clock_step(arrival, half_life=...)`:** mean step between consecutive arrivals (plus `stat="std"` for jitter, `stat="zeros"` for repeated timestamps, and `stat="backs"` for backward steps).
4. **Track stuck values with `rp.ops.run_length(value)`:** consecutive rows carrying an unchanged value (`1` whenever the value moves).
5. **Compute all four in `.rheon.with_windows`** with `clock` set to arrival time and a `gap_cap` past which decayed sums reset.

This self-contained recipe generates 4,000 quotes spaced 1 second apart that drift behind on rows 1,000–1,999, freeze price on rows 2,200–2,499, and slow to 5-second spacing on rows 3,000–3,399:

<details>
<summary>Generate synthetic input data (<code>feed.parquet</code>)</summary>

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl

# Simulate 4,000 quotes with planted drift (rows 1000-1999), frozen price (2200-2499), and slowdown (3000-3399).
rng = np.random.default_rng(20)
n = 4_000
row = np.arange(n)
arrival = np.cumsum(np.where((row >= 3_000) & (row < 3_400), 5.0, 1.0))   # 5 s spacing during slowdown
lag = 0.05 + rng.exponential(0.01, n)
lag += np.where((row >= 1_000) & (row < 2_000), 0.002 * (arrival - arrival[1_000]), 0.0)   # +2 ms/s drift
# Build random-walk price with a 300-row freeze and save the feed to Parquet.
price = np.round(100 + np.cumsum(rng.normal(0, 0.02, n)), 2)
price[2_200:2_500] = price[2_199]                                           # frozen price
start = datetime(2024, 5, 2, 9, 30)
pl.DataFrame({
    "arrived": [start + timedelta(seconds=float(a)) for a in arrival],
    "event": [start + timedelta(seconds=float(a - l)) for a, l in zip(arrival, lag)],
    "price": price,
}).write_parquet("feed.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1 to 5. Compute 1-minute decayed lag, drift, cadence, and price run length.
watch = pl.scan_parquet("feed.parquet").rheon.with_windows(
    lag=rp.ops.clock_lag("arrived", "event", half_life="1m"),
    drift=rp.ops.clock_drift("arrived", "event", half_life="1m"),
    step=rp.ops.clock_step("arrived", half_life="1m"),
    held=rp.ops.run_length("price"),
    clock="arrived", gap_cap="1m",
).collect()
for i in (900, 1_900, 2_450, 3_300):
    r = watch.row(i, named=True)
    print(f"row {i}, {r['arrived'].time()}: lag {r['lag']:.3f} s, drift {r['drift'] * 1000:.2f} ms/s, "
          f"step {r['step']:.2f} s, held {r['held']:.0f} rows")
```

```text
row 900, 09:45:01: lag 0.061 s, drift 0.01 ms/s, step 1.00 s, held 1 rows
row 1900, 10:01:41: lag 1.688 s, drift 1.99 ms/s, step 1.00 s, held 2 rows
row 2450, 10:10:51: lag 0.070 s, drift -0.59 ms/s, step 1.00 s, held 252 rows
row 3300, 10:45:05: lag 0.057 s, drift -0.00 ms/s, step 5.00 s, held 1 rows
```

Row 900 confirms healthy baseline lag (`~0.06 s`), row 1,900 surfaces the `1.7 s` lag and `1.99 ms/s` drift, row 2,450 reports `252` consecutive frozen rows, and row 3,300 tracks the `5.00 s` slowdown.

## Flag the rows to hold back

Combine Polars threshold expressions over the timing columns into a boolean flag, then pass weight `0` (or null weight) to prevent a model bank from learning on unhealthy rows ([Hold a row back](hold-a-row-back.md)).

1. **Write one boolean condition per failure mode,** such as `pl.col("lag") > 0.5` or `pl.col("held") >= 60`.
2. **Combine conditions with `pl.any_horizontal`** into a single `flag` column to filter or weight model input.
3. **Calibrate thresholds on a known-healthy baseline stretch** (for example, slightly above the healthy peak).

This check applies three thresholds to `watch` and reports when each alert triggers:

```python
# 1 & 2. Flag rows where latency, frozen run length, or arrival spacing crosses a threshold.
checks = {
    "late": pl.col("lag") > 0.5,
    "frozen": pl.col("held") >= 60,
    "slow": pl.col("step") > 2.0,
}
flagged = watch.with_columns(**checks).with_columns(flag=pl.any_horizontal(*checks))
for name in checks:
    first = flagged.filter(pl.col(name)).row(0, named=True)
    print(f"{name}: first at {first['arrived'].time()}, {flagged[name].sum()} rows")
print(f"flagged: {flagged['flag'].sum()} of {flagged.height} rows")
```

```text
late: first at 09:51:45, 819 rows
frozen: first at 10:07:39, 242 rows
slow: first at 10:21:25, 425 rows
flagged: 1486 of 4000 rows
```

Latency crosses `0.5 s` about 5 minutes after drift starts (`09:46:40`), and the frozen price flags on its 60th unchanged row. The decayed arrival step crosses `2.0 s` 17 rows after the `10:20:00` slowdown begins.

## Key parameters

Tune decay windows, step statistics, freeze tolerances, and gap resets across the timing operators and `.rheon.with_windows` with these parameters:

| parameter | default | effect |
|---|---|---|
| `half_life` (`clock_lag`, `clock_drift`, `clock_step`) | required | Decay half-life along the arrival clock (`float("inf")` weights every arrival equally). |
| `stat` (`clock_step`) | `"mean"` | Inter-arrival summary: `"mean"`, `"var"`, `"std"` (jitter), `"zeros"` (repeated timestamps), or `"backs"` (backward steps). |
| `abs_tol` (`run_length`) | `0.0` | Maximum absolute change still counted as unchanged for freeze detection. |
| `clock` (`with_windows`) | `None` (set to arrival column) | Arrival-timestamp column driving decay across all timing operators. |
| `gap_cap` (`with_windows`) | required with `clock` | Maximum arrival step before decayed sums reset; widen it past normal quiet stretches. |
| `group` (`with_windows`) | `None` | Partition timing operators and run lengths per venue, feed, or symbol. |

## Check the result

**Compare timing columns across a known-healthy stretch and a degraded stretch.** Healthy feeds exhibit low steady lag, near-zero drift, and short run lengths.

| what you see | what it means | what to do |
|---|---|---|
| large steady `lag` with `drift` near `0` | constant network or clock offset | set the lag threshold above the normal offset if rows remain usable |
| persistently positive `drift` | consumer cannot keep pace with feed, or clocks are drifting apart | increase consumer throughput or synchronize event/arrival clocks |
| high `run_length` on an active symbol | naturally quiet or illiquid price grid | calibrate the freeze threshold per symbol from a normal quiet period |
| null `drift` on initial rows | estimating a slope requires at least two distinct arrival timestamps | treat null drift as unflagged during warm-up |
| missing `half_life` error | timing operators require an explicit decay parameter | pass a finite `half_life` or `float("inf")` for equal weights |
| lag, drift, and step reset after quiet spells | a gap longer than `gap_cap` cleared the decayed sums | widen `gap_cap` past normal quiet intervals |

To audit column distributions, null rates, and recurring sentinels rather than live feed timing, switch to `audit` in [Check a stream's data quality](check-data-quality.md). To handle session boundaries, expected gaps, and step-backs inside a model bank, see [Handle sessions, gaps, and steps back](handle-sessions-gaps-and-steps-back.md).

## Next steps

Extend this workflow with these related guides and references:

- [Hold a row back](hold-a-row-back.md) — turn timing flags into weight `0` so stale rows receive predictions without corrupting model state.
- [Handle sessions, gaps, and steps back](handle-sessions-gaps-and-steps-back.md) — configure `gap_cap`, `session_gap`, `on_step_back`, and `restart_after_step_back`.
- [A stream's health: run lengths and two clocks](../WINDOWS.md#a-streams-health-run-lengths-and-two-clocks) — exact definitions and edge-case rules for `clock_lag`, `clock_drift`, `clock_step`, and `run_length`.
- [Check a stream's data quality](check-data-quality.md) — screen for NaNs, sentinels, and value-range violations with `audit`.
