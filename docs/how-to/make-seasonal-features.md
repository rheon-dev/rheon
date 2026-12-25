<!-- kind: how-to -->
# Make seasonal features

Turn recurring daily, weekly, monthly, or annual cycles into streaming columns that any feature-based model can weigh alongside its other inputs. Choose the operator that fits your pattern and latency requirement:

- **`rp.ops.fourier` and `rp.ops.calendar_fourier`** generate stateless sine and cosine basis columns directly in Polars `with_columns`. Use `fourier` for fixed spans (`"1d"`, `"1w"`) and `calendar_fourier` for variable-length calendar units (`"1mo"`, `"1q"`, `"1y"`).
- **`rp.ops.ewm_profile`** learns an online exponentially weighted mean, variance, or quantile for each phase bin of a period inside `.rheon.with_windows`, capturing sharp steps (like weekend drops) with zero lag.
- **`rp.ops.stl` and `rp.ops.mstl`** compute exact statsmodels-equivalent `STL` and `MSTL` LOESS decompositions (`trend`, `seasonal`, `resid`) over a trailing ring buffer emitted `lag` rows late for retrospective diagnostics and review.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipes (which write their own Parquet files).
- A `Datetime` or `Date` [clock](../GLOSSARY.md#time) column in clock order (or an integer clock for fixed-period `fourier`, `stl`, and `mstl`). Zoned `Datetime` clocks evaluate on local wall-clock time so daily peaks stay aligned across daylight-saving shifts.
- A feature-based model such as `ewridge`. See [Make features that look back over the stream](make-window-features.md) for how `.rheon.with_windows` attaches stateful window columns before a bank.

## Add Fourier terms of the day and the week

`rp.ops.fourier` computes sine and cosine pairs from each row's exact reduced phase within a fixed period. Because each term depends only on the current row's clock, it requires no state and no `.rheon.with_windows` call.

1. **Unpack `rp.ops.fourier(clock, period=..., harmonics=...)` inside `with_columns`.** The builder returns a list of Polars expressions named `{clock}_sin{i}_{period}` and `{clock}_cos{i}_{period}`.
2. **Add one call per fixed cycle**, such as `period="1d"` and `period="1w"`. Weekly periods anchor on Monday, matching Polars' `dt.truncate`.
3. **Increase `harmonics` for sharper shapes.** One harmonic fits a single smooth wave per cycle. Morning and evening peaks typically need three or four daily harmonics.
4. **Pass the generated column names into your spec's `features`.**

This recipe builds ten weeks of hourly load with peaks at `08:00` and `19:00` plus a `-15` weekend drop (`3` noise standard deviation), then compares daily-only Fourier features against daily plus weekly features:

<details>
<summary>Generate synthetic input data (<code>load.parquet</code>)</summary>

```python
from datetime import datetime

import numpy as np
import polars as pl

# Simulate ten weeks of hourly load: 08:00 and 19:00 peaks, -15 weekend drop, noise std 3.
rng = np.random.default_rng(17)
ts = pl.datetime_range(datetime(2024, 1, 1), datetime(2024, 3, 10, 23), "1h", eager=True)
hour = ts.dt.hour().to_numpy().astype(float)
weekend = ts.dt.weekday().to_numpy() >= 6
daily = 20 * np.exp(-((hour - 8) ** 2) / 2) + 25 * np.exp(-((hour - 19) ** 2) / 8)
load = 100 + daily - 15 * weekend + rng.normal(0, 3, len(ts))
pl.DataFrame({"ts": ts, "load": load}).write_parquet("load.parquet")
```

</details>

```python
from datetime import datetime

import polars as pl
from rheon import polars as rp

# Add four daily harmonics and three weekly harmonics lazily with with_columns.
terms = pl.scan_parquet("load.parquet").with_columns(
    *rp.ops.fourier("ts", period="1d", harmonics=4),
    *rp.ops.fourier("ts", period="1w", harmonics=3),
)
day = [c for c in terms.collect_schema().names() if c.endswith("_1d")]
week = [c for c in terms.collect_schema().names() if c.endswith("_1w")]
print(day)

# Fit two ewridge specs: daily harmonics alone vs. daily plus weekly harmonics.
fit = dict(targets=["load"], clock="ts", half_life="14d", gap_cap="2h")
specs = [
    rp.spec.ewridge("day", features=day, **fit),
    rp.spec.ewridge("day_week", features=day + week, **fit),
]
out = terms.rheon.fit_predict(specs).collect()

# Compare out-of-sample RMSE from February onward.
late = out.filter(pl.col("ts") >= datetime(2024, 2, 1))
for s in ("day", "day_week"):
    print(f"{s}: {((late[s].struct.field('pred_load') - late['load']) ** 2).mean() ** 0.5:.2f}")
```

```text
['ts_sin1_1d', 'ts_cos1_1d', 'ts_sin2_1d', 'ts_cos2_1d', 'ts_sin3_1d', 'ts_cos3_1d', 'ts_sin4_1d', 'ts_cos4_1d']
day: 8.00
day_week: 4.51
```

The irreducible noise floor is `3`. Daily harmonics capture the two intraday peaks but miss the weekend shift (`8.00` RMSE). Adding three weekly harmonics cuts RMSE to `4.51`, though smooth waves still round off the sharp step between Friday and Saturday.

## Add calendar Fourier terms for months, quarters, or years

Because months (`28` to `31` days), quarters, and years (`365` or `366` days) have variable lengths, `rp.ops.fourier` refuses `"1mo"`, `"1q"`, and `"1y"`. Use `rp.ops.calendar_fourier` instead to compute each row's exact fraction of its current calendar unit, matching statsmodels' `CalendarFourier` bit for bit.

1. **Call `rp.ops.calendar_fourier(clock, every="1mo", harmonics=...)` inside `with_columns`.** Accepted `every` units are `"1h"`, `"1d"`, `"1w"`, `"1mo"`, `"1q"`, and `"1y"`.
2. **Read the generated columns**, named `{clock}_cal_sin{i}_{every}` and `{clock}_cal_cos{i}_{every}` by default (or pass `prefix=` to customize the stem).

This recipe writes three dates spanning January and February and computes monthly calendar Fourier terms lazily from Parquet:

```python
from datetime import date

# Save three dates spanning a 31-day month and compute monthly calendar Fourier terms.
pl.DataFrame({"day": [date(2026, 1, 1), date(2026, 1, 16), date(2026, 2, 1)]}).write_parquet("months.parquet")
cal = (
    pl.scan_parquet("months.parquet")
    .with_columns(*rp.ops.calendar_fourier("day", every="1mo", harmonics=2))
    .collect()
)
print(cal.select("day", pl.col("day_cal_sin1_1mo", "day_cal_cos1_1mo").round(3)))
```

```text
shape: (3, 3)
┌────────────┬──────────────────┬──────────────────┐
│ day        ┆ day_cal_sin1_1mo ┆ day_cal_cos1_1mo │
│ ---        ┆ ---              ┆ ---              │
│ date       ┆ f64              ┆ f64              │
╞════════════╪══════════════════╪══════════════════╡
│ 2026-01-01 ┆ 0.0              ┆ 1.0              │
│ 2026-01-16 ┆ 0.101            ┆ -0.995           │
│ 2026-02-01 ┆ 0.0              ┆ 1.0              │
└────────────┴──────────────────┴──────────────────┘
```

Both month starts land at exact phase `0` (`sin=0.0`, `cos=1.0`), while January 16 sits just past mid-month (`cos=-0.995`).

## Learn the profile of each hour from the stream

`rp.ops.ewm_profile` maintains an exponentially weighted mean (or variance, standard deviation, or quantile) for each phase bin of a fixed period, such as all `168` hours of a week. It adapts to changing patterns and captures arbitrary steps cleanly, storing `56` bytes of state per phase bin.

1. **Call `rp.ops.ewm_profile` with `period` and `bins`**, such as `period="1w", bins=168` for hourly bins across the week.
2. **Set `closed="left"` whenever the profile feeds a model predicting that same column.** Leaving the default `closed="right"` includes the current row's target inside its own profile feature, causing target leakage.
3. **Set `half_life`** to control how quickly older cycles lose weight within each phase bin.
4. **Evaluate it with `.rheon.with_windows` and pass the column name to `features`.** Each bin stays null until its first observation arrives, so models skip the first full cycle automatically.

This recipe learns the 168-hour weekly profile of `load.parquet` and fits `ewridge` on it:

```python
# Compute the lagged 168-hour weekly profile and fit an ewridge model on it.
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

Because each hour of the week keeps its own bin, the profile captures the exact Friday-to-Saturday step and drops RMSE to `3.47`, close to the noise floor of `3`.

## Decompose trend and seasons with STL and MSTL

`rp.ops.stl` and `rp.ops.mstl` run statsmodels-equivalent `STL` and `MSTL` decompositions inside `.rheon.with_windows`, splitting a regularly spaced series into `"trend"`, `"seasonal"`, and `"resid"` components. Because LOESS smoothers revise recent points as new rows arrive, each value is emitted `lag` learned rows late once it stabilizes—making STL and MSTL retrospective analysis tools rather than next-row features.

1. **Call `rp.ops.stl(col, period=..., component=...)`** for a single cycle, or `rp.ops.mstl(col, periods=[...], component=...)` for multiple cycles (add `season=<p>` when reading `component="seasonal"` in MSTL).
2. **Keep `closed="left"` (the default) to avoid leaking the current row.** By default, `stl` holds a trailing ring of `W = 2h + 1` rows and emits row `t - lag` at row `t` (`lag = h + 1`). With `h = period * (seasonal - 1) / 2`, a `period=24` daily cycle gives `73` hours of lag.
3. **Check `max_state_bytes` for long cycles.** Each group's ring stores `8 W + 24` bytes against the `256 KB` default cap.

This recipe simulates three weeks of hourly load with a linear trend, a daily wave, and a single `+25` shock at hour `300`, then extracts `"trend"` and `"resid"` with `rp.ops.stl`:

```python
# Simulate three weeks of hourly load with a daily cycle, linear trend, and a +25 shock at t = 300.
hours = 21 * 24
pl.DataFrame({"t": range(hours)}).with_columns(
    load=100 + 0.05 * pl.col("t") + 10 * ((pl.col("t") % 24 - 12).abs() < 4).cast(pl.Float64)
    + pl.when(pl.col("t") == 300).then(25.0).otherwise(0.0)
).write_parquet("stl_load.parquet")

# Extract trend and remainder via STL (default lag is 73 hours for period=24).
stl_out = pl.scan_parquet("stl_load.parquet").rheon.with_windows(
    level=rp.ops.stl("load", period=24, component="trend"),
    surprise=rp.ops.stl("load", period=24, component="resid"),
    clock="t", gap_cap=1.0,
).collect()
print(stl_out.filter(pl.col("t").is_in([372, 373, 374])).select("t", pl.col("level", "surprise").round(2)))
```

```text
shape: (3, 3)
┌─────┬────────┬──────────┐
│ t   ┆ level  ┆ surprise │
│ --- ┆ ---    ┆ ---      │
│ i64 ┆ f64    ┆ f64      │
╞═════╪════════╪══════════╡
│ 372 ┆ 118.83 ┆ -0.67    │
│ 373 ┆ 118.87 ┆ 17.15    │
│ 374 ┆ 118.93 ┆ -0.67    │
└─────┴────────┴──────────┘
```

The shock planted at `t = 300` surfaces cleanly in `surprise` `73` hours afterward at `t = 373` (`17.15`), while `level` stays smooth. For multiple overlapping cycles, pass `periods=[...]` to `rp.ops.mstl`:

```python
# Decompose two overlapping cycles (periods 3 and 5) and extract the period-3 seasonal component.
multi_x = [float(i % 3 + 2 * (i % 5) + i // 15) for i in range(80)]
pl.DataFrame({"t": range(80), "x": multi_x}).write_parquet("multi.parquet")
three = rp.ops.mstl("x", periods=[3, 5], component="seasonal", season=3)
mstl_out = pl.scan_parquet("multi.parquet").rheon.with_windows(
    three.alias("s3"), clock="t", gap_cap=10.0
).collect()
print(mstl_out["s3"].is_not_null().sum())
```

```text
9
```

With default MSTL smoother spans (`11` and `15`), the trailing window requires `71` rows before emitting its first decomposed value, leaving `9` non-null rows out of `80`.

## Key parameters

Choose cycle spans, basis resolution, leakage boundaries, and state caps across seasonal operators with these main parameters:

| parameter | default | effect |
|---|---|---|
| `period` / `every` | required | Fixed cycle length for `fourier`, `ewm_profile`, and `stl` (`"1d"`, `"1w"`, or integer slots), or calendar unit for `calendar_fourier` (`"1mo"`, `"1q"`, `"1y"`). |
| `harmonics` (`fourier`, `calendar_fourier`, `ewm_profile`) | required (`None` on `ewm_profile`) | Number of sine/cosine pairs (`2 * harmonics` terms); higher counts resolve sharper intraday or seasonal peaks. |
| `bins` / `half_life` (`ewm_profile`) | `None` / required | Cuts each period into `bins` phase buckets (such as `168` hours per week) and decays older cycles by `half_life`. |
| `closed` (`ewm_profile`, `stl`, `mstl`) | `"right"` (`ewm_profile`), `"left"` (`stl`/`mstl`) | Pass `closed="left"` on `ewm_profile` when profiling the target column itself so each row excludes its own value. |
| `center` (`ewm_profile` with `stat="quantile"`) | `0.0` | The quantile is within 0.78% of its distance from `center`. For a series far from 0 beside its spread, set it to `"first"` or a number near the level, and allow it a larger `max_state_bytes`. |
| `component` / `seasonal` (`stl`, `mstl`) | `"trend"` / `7` | Selects `"trend"`, `"seasonal"`, or `"resid"` and sets the odd LOESS seasonal smoother span (controlling trailing lag). |
| `max_state_bytes` (`ewm_profile`, `stl`, `mstl`) | `262144` (256 KiB) | Per-group ring or bin budget (at most `max_total_bytes`); increase it for long STL/MSTL seasonal periods. |

## Check the result

**Compare out-of-sample RMSE after warm-up against the irreducible noise level**, as in the `fourier` and `ewm_profile` recipes. Useful seasonal features push prediction error down toward the noise floor.

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` saying `period` is a calendar unit | `fourier` accepts fixed spans only, whereas calendar units vary in length | use `rp.ops.calendar_fourier` with `every="1mo"`, `"1q"`, or `"1y"` |
| `ValueError` rejecting a float clock column | phase reduction uses exact integer arithmetic | cast the clock column to an integer or `Datetime` |
| sharp peaks get rounded off | too few Fourier harmonics for the cycle shape | increase `harmonics`, or use `ewm_profile` with `bins` |
| the profile column is null during the first period | each phase bin needs at least one prior row before reporting | exclude the warm-up cycle from evaluation; models skip null feature rows automatically |
| a model using `ewm_profile` looks unrealistically accurate | `closed="right"` leaked each row's own target into its profile feature | pass `closed="left"` |
| daily peaks shift by one hour across daylight saving | the clock is in UTC while the underlying activity follows local wall time | attach the local zone with `dt.replace_time_zone` or `dt.convert_time_zone` |

When you want the model itself to difference and track seasonal dynamics without building feature columns, switch to `sarima` or `holt` in [Forecast a seasonal series](forecast-a-seasonal-series.md); to discover unknown cycle periods first, see [Find the periods in a series](find-the-periods-in-a-series.md).

## Next steps

Extend this workflow with related guides and references:

- [Forecast a seasonal series](forecast-a-seasonal-series.md) — compare `sarima`, `holt`, and seasonal features directly on cyclical targets.
- [Find the periods in a series](find-the-periods-in-a-series.md) — detect dominant frequencies with `spectral` before picking periods.
- [Make features that look back over the stream](make-window-features.md) — chain stateful window operators inside `.rheon.with_windows`.
- [Seasonal terms, and STL and MSTL read late](../WINDOWS.md#seasonal-terms-and-stl-and-mstl-read-late) — delay mechanics, phase-bin details, and [ops API reference](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.fourier).
