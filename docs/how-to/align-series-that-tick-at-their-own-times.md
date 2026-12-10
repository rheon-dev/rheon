<!-- kind: how-to -->
# Align series that tick at their own times

Synchronize asynchronous tick streams—such as trades from multiple stocks—onto a streaming refresh grid with `rp.stream.refresh_time`, measure staleness with `age=True`, and bound multi-group memory with `group_close="monotone"`. Then fit covariance or regression models on the aligned price changes in one lazy pass.

## Prerequisites

Prepare the library and long-form tick data:

- rheon installed with Polars, plus NumPy for the simulated multi-asset recipe.
- Ticks in long form (one row per tick): a `series` column, a [clock](../GLOSSARY.md#time) column, and a numeric `value` column. Convert a wide frame to long form with Polars' `unpivot` (`index` set to the clock column, as `unpivot(index="t", variable_name="symbol", value_name="px")`).
- Ticks sorted in clock order within each `group` ([Put rows in clock order](put-rows-in-clock-order.md)). Float clock values must be finite and at most `1e100` in magnitude ([the range of numbers](../DATA-QUALITY.md#the-range-of-numbers)).

## Put the series on one refresh grid

`rp.stream.refresh_time` emits one *refresh time* whenever **every** tracked series has ticked at least once since the previous refresh time, without interpolating missing ticks.

1. **Call `rp.stream.refresh_time` with `series`, `names`, `clock`, and `value`.** `names` declares all tracked series and fixes output column order. Any tick whose `series` is absent from `names` is refused by name. Add `group=` (such as trading day) to run an independent refresh grid per group.
2. **Read the aligned output rows.** `time_refresh` records the completing tick's timestamp, and `<s>_value` holds each series' latest observation there. `n_obs_<s>` counts ticks of `s` since the previous refresh time (retaining the last).
3. **Check `retained_fraction` before trusting a correlation:** it measures `m / sum(n_obs)`, the fraction of ticks retained across each interval.

This recipe aligns eight ticks across three symbols on numeric clock `t`:

```python
import polars as pl
from rheon import polars as rp

ticks = pl.DataFrame({
    "symbol": ["AAA", "BBB", "AAA", "CCC", "BBB", "AAA", "AAA", "CCC"],  # series identifier
    "t": [0.4, 0.9, 1.3, 1.6, 2.2, 2.5, 2.8, 3.1],                      # clock-ordered tick times
    "px": [100.0, 20.0, 100.2, 50.0, 20.1, 100.1, 100.4, 49.9],         # observed prices
})
grid = rp.stream.refresh_time(ticks, series="symbol", names=["AAA", "BBB", "CCC"],   # 1. align series
                              clock="t", value="px")
print(grid.columns)                                                                  # 2. output schema
for row in grid.rows():                                                              # 2 & 3. one row per refresh time
    print(row)
```

```text
['time_refresh', 'AAA_value', 'BBB_value', 'CCC_value', 'n_obs_AAA', 'n_obs_BBB', 'n_obs_CCC', 'retained_fraction']
(1.6, 100.2, 20.0, 50.0, 2, 1, 1, 0.75)
(3.1, 100.4, 20.1, 49.9, 2, 1, 1, 0.75)
```

`CCC`'s ticks at `1.6` and `3.1` complete the two refresh times (`AAA`'s tick at `0.4` is superseded by `1.3`). Although every row looks synchronous, each series' value can be as old as its own inter-tick interval.

## Measure staleness with `age=True`

**Pass `age=True` to emit how old each series' retained observation is at every refresh time, then filter out stale points.** For each series `s`, `refresh_time` adds `<s>_age` (`a_age` and `b_age` under `pairs=True`). That column equals `time_refresh` minus the tick's clock (`Duration` on temporal clocks, and `0` for the completing series).

1. **Add `age=True` to `rp.stream.refresh_time`.** When resuming from a saved state, `age` must match the setting used when the state was saved.
2. **Filter out stale refresh times in Polars** using `pl.max_horizontal("AAA_age", ...)`.

This check runs `age=True` on `ticks` and keeps only refresh times where every series is at most `0.8` clock units old:

```python
# Emit per-series observation age and drop refresh times where any quote is older than 0.8 units.
aged = rp.stream.refresh_time(
    ticks, series="symbol", names=["AAA", "BBB", "CCC"],
    clock="t", value="px", age=True,
)
fresh = aged.filter(pl.max_horizontal("AAA_age", "BBB_age", "CCC_age") <= 0.8)
for r in aged.select("time_refresh", "AAA_age", "BBB_age", "CCC_age").iter_rows(named=True):
    print(f"t={r['time_refresh']:.1f}: ages AAA={r['AAA_age']:.1f}, BBB={r['BBB_age']:.1f}, CCC={r['CCC_age']:.1f}")
print(f"points within 0.8 age limit: {fresh.height} of {aged.height}")
```

```text
t=1.6: ages AAA=0.3, BBB=0.7, CCC=0.0
t=3.1: ages AAA=0.3, BBB=0.9, CCC=0.0
points within 0.8 age limit: 1 of 2
```

At `t = 3.1`, `BBB`'s retained price came from `t = 2.2` (`0.9` units stale), so the age threshold retains only the first refresh time.

## Fit models on the refresh grid

Feed the refresh grid's price changes directly into a model bank using `time_refresh` as the spec's clock:

1. **Difference each `<s>_value` column via Polars' `diff()`** inside `.select(...)`.
2. **Set `clock="time_refresh"` and an appropriate `gap_cap`** on each spec (`10.0` here for refresh times ~2 clock units apart).
3. **Chain `.rheon.fit_predict(specs)` directly onto the lazy refresh query** so alignment and fitting execute in one streaming pass (the first refresh time has null differences and is skipped automatically).

This self-contained recipe simulates three asynchronous assets sharing a common random walk plus equal-variance idiosyncratic noise (true correlation `0.5`, true regression slopes `1/3` each). It then contrasts refresh-time alignment against as-of sampling every `0.1` clock units:

```python
import numpy as np

# Simulate three asynchronous tick streams sharing a common factor (true correlation 0.5).
rng = np.random.default_rng(1)
steps = 200_000                                          # latent price path on a 0.01-unit grid
shared = np.cumsum(rng.normal(0.0, 0.1, steps))          # common factor random walk
# Sample independent Poisson tick times (~1 per clock unit) and merge in clock order.
names = ["AAA", "BBB", "CCC"]
frames = []
for s in names:
    price = shared + np.cumsum(rng.normal(0.0, 0.1, steps))    # add equal-variance idiosyncratic noise
    t = np.cumsum(rng.exponential(1.0, 2_100))
    t = t[t < 2_000]                                     # irregular arrival times on [0, 2000)
    frames.append(pl.DataFrame({"symbol": s, "t": t, "px": price[(t * 100).astype(int)]}))
pl.concat(frames).sort("t").write_parquet("own_times.parquet")   # globally clock-ordered stream

# Align ticks lazily on refresh times and fit ew_cov + ewridge in one streaming pass.
grid = rp.stream.refresh_time(pl.scan_parquet("own_times.parquet"), series="symbol", names=names,
                              clock="t", value="px")    # returns a lazy query
returns = grid.select("time_refresh", *(pl.col(f"{s}_value").diff().alias(s) for s in names))  # 1. price changes
specs = [
    rp.spec.ew_cov("comove", features=names, stats=["corr"],
                   clock="time_refresh", gap_cap=10.0, half_life=float("inf")),          # 2. refresh clock
    rp.spec.ewridge("fit", targets=["AAA"], features=["BBB", "CCC"],
                    clock="time_refresh", gap_cap=10.0, half_life=float("inf")),
]
out = returns.rheon.fit_predict(specs).collect()         # 3. execute alignment + models together
# Print final refresh-grid correlations and regression slopes.
last = out.row(-1, named=True)
print(f"{out.height} refresh times from {pl.read_parquet('own_times.parquet').height} ticks")
print("on the refresh grid: corr " + ", ".join(f"{last['comove'][f'corr_{a}_{b}']:.2f}" for a, b in [("AAA", "BBB"), ("AAA", "CCC"), ("BBB", "CCC")])
      + f"; AAA on BBB {last['fit']['coef'][1]:.2f}, on CCC {last['fit']['coef'][2]:.2f}")

# Compare against forward-filling onto a fine fixed 0.1-unit grid via join_asof.
ticks_by_series = pl.read_parquet("own_times.parquet").partition_by("symbol", as_dict=True)
fine = pl.DataFrame({"t": np.arange(0.0, 2_000.0, 0.1)})
for s in names:                                          # carry each series' latest price onto the 0.1 grid
    fine = fine.join_asof(ticks_by_series[(s,)].select("t", pl.col("px").alias(s)), on="t")
moves = fine.select(pl.col(names).diff()).drop_nulls()
print(f"on a grid every 0.1: corr {moves.corr()['AAA'][1]:.2f}, {moves.corr()['AAA'][2]:.2f}, {moves.corr()['BBB'][2]:.2f}")
```

```text
1064 refresh times from 5835 ticks
on the refresh grid: corr 0.34, 0.32, 0.36; AAA on BBB 0.27, on CCC 0.23
on a grid every 0.1: corr 0.01, 0.02, 0.02
```

Fixed `0.1`-unit sampling collapses correlation to `0.01–0.02` ([Why the correlation falls](../explanation/asynchronous-series.md#why-the-correlation-falls)), whereas refresh-time sampling recovers roughly two-thirds of the planted `0.5` ([The two ways out](../explanation/asynchronous-series.md#the-two-ways-out)).

## Bound memory across growing groups

**Pass `group_close="monotone"` whenever your `group` column increases monotonically (such as a trading day) so closed groups release their state immediately.** Without `group_close="monotone"`, `refresh_time` retains every open group for the entire run. It warns at half of and at the default `1 GiB` `max_total_bytes` cap, or refuses new groups past an explicit `max_total_bytes` limit ([Bound memory](bound-memory.md)).

Under `group_close="monotone"`:

- Group keys must arrive in non-decreasing order (numeric order for integer columns, lexicographic otherwise) with zero nulls.
- When a larger group key arrives, every preceding group closes and drops its grid state (along with any incomplete pending refresh time), holding active memory to a single group.
- A state saved with `group_close="monotone"` must be resumed with `group_close="monotone"`.

```python
# Align two series across three ascending trading days while keeping only one day in memory.
daily_ticks = pl.DataFrame({
    "day": [1, 1, 1, 2, 2, 2, 3, 3, 3],
    "symbol": ["AAA", "BBB", "AAA", "AAA", "BBB", "BBB", "BBB", "AAA", "AAA"],
    "t": [1.0, 1.5, 2.0, 1.0, 1.5, 2.0, 1.0, 1.5, 2.0],
    "px": [100.0, 20.0, 100.2, 101.0, 20.5, 20.6, 21.0, 102.0, 102.3],
})
daily_grid = rp.stream.refresh_time(
    daily_ticks,
    series="symbol", names=["AAA", "BBB"], clock="t", value="px",
    group="day", group_close="monotone",   # drop each finished day when the next day begins
    max_total_bytes=64 * 1024,             # refuse if open groups ever exceed 64 KiB
)
print(daily_grid.select("day", "time_refresh", "AAA_value", "BBB_value").rows())
```

```text
[(1, 1.5, 100.0, 20.0), (2, 1.5, 101.0, 20.5), (3, 1.5, 102.0, 21.0)]
```

## Key parameters

Tune alignment granularity, staleness reporting, and per-group memory with these main `rp.stream.refresh_time` parameters:

| parameter | default | effect |
|---|---|---|
| `names` | required | Declares every tracked series and fixes output column order; ticks outside `names` are refused. |
| `pairs` | `False` | Runs an independent two-series refresh grid per unordered pair (`a\|b`) so one slow series does not throttle faster pairs. |
| `age` | `False` | Emits `<s>_age` (`a_age` and `b_age` with `pairs=True`) measuring how old each retained observation is at `time_refresh`. |
| `group` | `None` | Runs an independent refresh grid per group key (such as trading day). |
| `group_close` | `None` | Set `"monotone"` on non-decreasing group keys to drop closed groups immediately and keep memory at one group. |
| `on_step_back` | `"error"` | Refuses backward clock steps by default; pass `"skip"` to drop late ticks with a `ReadinessWarning`. |
| `max_total_bytes` | `None` | Caps total open-group state bytes; default `None` warns at 512 MiB and 1 GiB without refusing chunks. |

## Check that it worked

**Inspect `retained_fraction` and each `n_obs_<s>` column.** Because a joint refresh grid advances at the pace of the slowest series, fast series discard many intermediate ticks while the bottleneck series keeps `n_obs` near `1`.

| what you see | what it means | what to do |
|---|---|---|
| low `retained_fraction` with one series showing large `n_obs` | one slow series throttles the entire joint grid | pass `pairs=True` to run an independent two-series refresh grid per unordered pair (`pair = "a\|b"`, columns `group`, `pair`, `time_refresh`, `a_value`, `b_value`, optional `a_age`/`b_age`, `n_obs_a`, `n_obs_b`, `retained_fraction`), then filter by `pair` and difference `a_value` and `b_value` |
| step-back error naming a row | ticks are not clock-ordered within a group | sort ticks by clock within each `group`, or pass `on_step_back="skip"` to drop late ticks (emitting one `ReadinessWarning` per run) |
| error naming an unlisted series | a tick's `series` value is absent from `names` (such as a typo) | add the series to `names` or filter it out before calling `refresh_time` |
| `ValueError` on resume naming `age` or `group_close` | the resumed call changed `age` or `group_close` from the saved state | pass the exact `age` and `group_close` settings used when saving |

When you want regular time, volume, or dollar bars instead of event-driven refresh points, switch to [Aggregate ticks into bars](aggregate-ticks-into-bars.md); to merge pre-sorted streams without waiting for every series to tick, see [Merge streams by the clock](merge-streams-by-the-clock.md).

## Next steps

Extend this workflow with related guides and references:

- [Series that tick at their own times](../explanation/asynchronous-series.md) — why fine fixed grids attenuate correlation and how refresh-time alignment avoids it.
- [Estimate a block's covariance from ticks](estimate-a-blocks-covariance-from-ticks.md) — compute noise-robust realized covariance (`rcov`) on aligned tick changes.
- [A `refresh_time` run's state](../STATE-WORKFLOW.md#a-refresh_time-runs-state) — save and resume `refresh_time` across file boundaries.
- [`refresh_time` API reference](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.refresh_time) — complete parameter list, output columns, and state options.
