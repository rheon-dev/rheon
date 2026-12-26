<!-- kind: how-to -->
# Choose Holt's smoothing

Configure `holt` to extrapolate a target's level and trend at the right forgetting speed, turn off the trend for a flat baseline, emit multi-horizon extrapolations with `forecast_spans`, or initialize from known states. For seasonal Holt-Winters (`seasonal="add"` or `"mul"`) and damped trends (`damping_half_life`), see [Forecast a seasonal series](forecast-a-seasonal-series.md#fit-seasonal-holt-winters-with-holt).

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipes (which build and save their own Parquet files).
- An optional [clock](../GLOSSARY.md#time) column, paired with the `gap_cap` that any clock requires. Without a clock, each row counts as `1` clock unit (the recipes use a clock `t` stepping by `1` per row, matching the no-clock case).
- Familiarity with [`rheon.spec.holt`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.holt) parameters and its equations in [MODELS.md](../models/forecasting-and-trees.md#holt--holts-linear-trend).

## Set how fast the level and the trend forget

`holt` tracks a level and a slope for each target, predicting `level + trend * Δclock` using elapsed clock time since the target's previous observation. Each state decays at its own [half-life](../GLOSSARY.md#time).

**Set the level's decay with `half_life`, matching every other model.** Passing `level_half_life` raises a `TypeError` naming `half_life`.

1. **Set `half_life` in clock units for the level's memory.** Shorter half-lives track a wandering level quickly, while longer half-lives average out more observation noise.
2. **Set `trend_half_life` for the slope's memory.** By default it equals four times `half_life`, so the trend adapts four times slower than the level.
3. **Pass `trend_half_life=float("inf")` to estimate the full-history drift.** The slope then uses the exact line-fit gain. When `half_life=float("inf")` as well, `holt` matches the weighted least-squares line of the target on the clock to machine precision. With a finite level half-life, the slope learns from residuals against a decaying level and lands close to the global slope (within `0.2%` to `1%` at `half_life=5` over `3,000` noisy linear rows).

## Make the prediction flat

**Set `trend=False` for simple exponential smoothing.** Holding the trend at `0` turns `holt` into an exponentially weighted mean of past target values.

1. **Pass `trend=False` alongside `half_life`.** Each learned target row enters the level weighted by its row weight times `0.5 ** (age / half_life)`.
2. **Omit `trend_half_life`.** The builder refuses `trend_half_life` when `trend=False`.

This recipe generates `3,000` rows along a noisy line of slope `0.05`. It fits three `holt` specs: a global line fit (both half-lives `inf`), a full-history drift with `half_life=5.0`, and a flat smoother (`trend=False`) at half-life `20`. It checks each result against NumPy's `polyfit` and Polars' `ewm_mean`:

<details>
<summary>Generate synthetic input data (<code>line.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 3,000 rows along y = 10 + 0.05*t with unit-variance noise (1 row per clock unit).
rng = np.random.default_rng(2)
n = 3_000
t = np.arange(n, dtype=float)
y = 10.0 + 0.05 * t + rng.standard_normal(n)
pl.DataFrame({"t": t, "y": y}).write_parquet("line.parquet")
```

</details>

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Fit a global line, a fast-level global-drift model, and a flat exponential smoother.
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

# Verify each fit against NumPy polyfit and Polars ewm_mean.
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

With both half-lives set to `inf`, `holt` matches NumPy's least-squares slope to six decimal places. Shortening the level half-life to `5` shifts the estimated drift by `0.7%`. With `trend=False`, the level matches Polars' `ewm_mean(adjust=True)` and the trend stays at `0.0`.

## Choose the half-lives from the stream's own errors

Because `half_life` accepts a list as an in-spec [grid](../GLOSSARY.md#grids) while `trend_half_life` takes a single value, pair each `trend_half_life` value with a spec holding the list of level half-lives.

1. **Create a partial builder with `functools.partial`** that fixes the level grid, such as `functools.partial(rheon.spec.holt, targets=["y"], half_life=[5.0, 20.0, 80.0])`.
2. **Pass the builder and `{"trend_half_life": [...]}` to `rp.eval.grid_search`.** It creates one spec per trend half-life and evaluates every `(level, trend)` pair out-of-sample.
3. **Select the top-ranked pair for future streams** via `table.filter(kind="candidate", rank=1).select("trend_half_life", "half_life")`. Report the `"choice"` row's MSE as your out-of-sample score, because it selects each span's winner strictly from prior rows.

This recipe scores nine `(level, trend)` combinations on `line.parquet` (where the noise floor is `1.00`):

```python
import functools

# Build one 3-level grid spec per trend_half_life (9 grid points total) and score out-of-sample.
holt = functools.partial(rp.spec.holt, targets=["y"], clock="t", gap_cap=10.0, half_life=[5.0, 20.0, 80.0])
table = rp.eval.grid_search(pl.scan_parquet("line.parquet"), holt, {"trend_half_life": [100.0, 1_000.0, inf]})

# Print the top three pairs and the out-of-sample choice MSE.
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

Because the true slope stays constant on `line.parquet`, the longest memories win.

When the true slope drifts over time, shorter half-lives win instead. In steady state, a level half-life corresponds to the textbook smoothing gain `α = 1 − 2^(−1/half_life)` (so `half_life=8` gives `α` equal to `0.083`). This recipe simulates a wandering local linear trend over `30,000` rows and scores `25` `(level, trend)` pairs:

```python
import functools

import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate a 30,000-row local linear trend where both slope and level drift stochastically.
rng = np.random.default_rng(12)
n = 30_000
slope = np.cumsum(rng.normal(0, 0.002, n))
level = np.cumsum(slope + rng.normal(0, 0.1, n))
pl.DataFrame({"t": np.arange(n, dtype=float), "y": level + rng.standard_normal(n)}).write_parquet("trend.parquet")

# Evaluate 5 trend half-lives across 5 level half-lives (25 fits in one search).
holt = functools.partial(rp.spec.holt, targets=["y"], clock="t", gap_cap=5.0, half_life=[2.0, 4.0, 8.0, 16.0, 32.0])
table = rp.eval.grid_search(pl.scan_parquet("trend.parquet"), holt, {"trend_half_life": [25.0, 100.0, 400.0, 1_600.0, float("inf")]})

# Print the top three pairs alongside each level half-life's steady-state alpha.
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

Here `half_life=8` and `trend_half_life=25` rank first—a trend forgetting faster than the default `4×` ratio to keep up with the drifting slope. Out-of-sample selection reaches `1.1342` MSE, nearly matching the hindsight winner (`1.1331`).

## Forecast several spans ahead

While `pred_<t>` predicts the current row, `forecast_spans` projects the pre-row level and trend a clock span `Δ` further ahead. For each span it writes both the single-horizon extrapolation `forecast_h<Δ>_<t>` and its integral `forecast_sum_h<Δ>_<t>` (the cumulative total over `[0, Δ]`). Spans are measured in clock units rather than row counts because future arrival times are unknown. `kalman` offers the same `forecast_spans` parameter plus prediction variances `forecast_var_h<Δ>_<t>` ([Choose a Kalman drift speed](choose-a-kalman-drift-speed.md)), while `garch` uses row-counted `forecast_rows` for volatility horizons ([Forecast a return's variance](forecast-a-returns-variance.md)).

1. **Pass `forecast_spans=[10, 100]`** in clock units, or durations such as `"30d"` on a temporal clock. Pass a `dict` to give horizons custom names.
2. **Read `forecast_h10_<t>` and `forecast_sum_h10_<t>`** from the spec's output column on each row.

This recipe extrapolates `line.parquet` from [Make the prediction flat](#make-the-prediction-flat) by `10` and `100` clock units past every row and checks the last row against the true line:

```python
# Project the fitted line 10 and 100 clock units past every row.
ahead = rp.spec.holt("ahead", targets=["y"], clock="t", gap_cap=10.0, half_life=80.0,
                     trend_half_life=float("inf"), forecast_spans=[10, 100])
out = pl.scan_parquet("line.parquet").rheon.fit_predict([ahead]).collect()
last = out.select("t", pl.col("ahead").struct.unnest()).row(-1, named=True)
for span in (10, 100):
    truth = 10.0 + 0.05 * (last["t"] + span)                     # exact planted line value at t + span
    print(f"{span:>3} past t = {last['t']:.0f}: forecast {last[f'forecast_h{span}_y']:.2f}, "
          f"the line {truth:.2f}; summed over the span {last[f'forecast_sum_h{span}_y']:.1f}")
```

```text
 10 past t = 2999: forecast 160.51, the line 160.45; summed over the span 1602.6
100 past t = 2999: forecast 165.01, the line 164.95; summed over the span 16250.7
```

Both extrapolations land within `0.06` of the true line. Note that `holt` refuses `forecast_spans` alongside `seasonal`, `damping_half_life`, or `start="heuristic"` ([Forecast a seasonal series](forecast-a-seasonal-series.md#fit-seasonal-holt-winters-with-holt)).

## Start from a known level and trend

By default (`start="warm"`), `holt` starts with zero weight: the first row initializes the level, and early slopes depend on just a few noisy points. When you already know the starting level and slope from a previous run or external fit, pass `start="known"`. `holt` reads it as the state of a fit that has run for a long time on rows like the ones to come. On rows of weight 1 one clock unit apart, every step then uses fixed gains (`α = 1 − 2^(−1/half_life)` on the level) and matches statsmodels' `ExponentialSmoothing`.

The first row moves the level by `1 − 2^(−T/half_life)` of its error, whatever its weight, where `T` is the clock since the start. The rows then set their own rate and unit of weight, so multiplying every weight by a constant changes no forecast.

1. **Pass `start="known"` with `initial_level` and `initial_trend`**, specifying the state one clock unit before the first row (one second on a temporal clock, one season bucket under `seasonal`). `initial_trend` is per clock unit (whereas statsmodels' is per row). Pass a list of values when fitting multiple targets.
2. **Set `min_weight=0`.** Because `weight_sum` starts at `0`, the default `min_weight` withholds row `0` even when initial states are provided.
3. **Keep your chosen `half_life` and `trend_half_life`.** They decide how fast the start is forgotten.
4. **Use a clock unit near the rows' spacing.** With 60 rows a clock unit, the first row alone overrides most of the start, and the next ten rows' error is 2.6 times what it could be.
5. **Avoid a first row of unusual weight.** One 100 times lighter or heavier than the rest costs about 1.7 times the error over ten rows, gone after about 50.
6. **Do not start from a guess.** A poor level is kept for a half-life. Use `"warm"` or `"heuristic"` instead.
7. **Run the query and inspect the opening predictions.**

This recipe compares `start="warm"` against `start="known"` initialized with the true state (`9.95` level, `0.05` slope) on `line.parquet` from [Make the prediction flat](#make-the-prediction-flat):

```python
# Compare warm start against known initialization one clock unit before row 0.
common = dict(targets=["y"], clock="t", gap_cap=10.0, half_life=80.0, trend_half_life=320.0, min_weight=0.0)
specs = [
    rp.spec.holt("warm", **common),
    rp.spec.holt("known", start="known", initial_level=9.95, initial_trend=0.05, **common),
]
out = pl.scan_parquet("line.parquet").rheon.fit_predict(specs).collect()

# Compare opening predictions and MSE across early, middle, and late rows.
for name in ("warm", "known"):
    err = out.select(sq=(pl.col("y") - pl.col(name).struct.field("pred_y")) ** 2)["sq"]
    print(f"{name:>5}: first prediction {out[name].struct.field('pred_y')[0]}, mse rows 0-9 {err[:10].mean():.2f}, "
          f"rows 10-99 {err[10:100].mean():.2f}, rows 100 on {err[100:].mean():.2f}")
```

```text
 warm: first prediction None, mse rows 0-9 3.21, rows 10-99 0.96, rows 100 on 1.01
known: first prediction 10.0, mse rows 0-9 1.22, rows 10-99 0.88, rows 100 on 1.01
```

`start="warm"` produces `None` on row `0` and has `3.21` MSE over rows `0` to `9` while the early trend stabilizes. `start="known"` predicts `10.0` immediately on row `0` and keeps early MSE near the `1.00` noise floor. From row `100` onward, both starts converge identically as initial conditions decay away.

## Key parameters

Control level and slope decay, multi-horizon extrapolation, and startup initialization on `rp.spec.holt` with these six parameters:

| parameter | default | effect |
|---|---|---|
| `half_life` | required (or `lam`) | Decay half-life for the level in rows or clock units; accepts a list to form an in-spec grid. |
| `trend_half_life` | `4 × half_life` | Decay half-life for the slope in clock units; pass `float("inf")` for global drift (refused when `trend=False`). |
| `trend` | `True` | Track level plus linear slope (`True`) or hold slope at `0` for simple exponential smoothing (`False`). |
| `forecast_spans` | `None` | List or dict of clock horizons `Δ` emitting `forecast_h<Δ>_<t>` and `forecast_sum_h<Δ>_<t>` (refused with `seasonal`, `damping_half_life`, or `start="heuristic"`). |
| `start` | `"warm"` | Startup mode: `"warm"` learns from zero weight, `"known"` matches statsmodels' fixed gains from given initial states, and `"heuristic"` initializes from statsmodels' heuristic on opening rows and adapts from those buffered rows' weight afterward. |
| `initial_level`, `initial_trend` | `None` | Level and per-clock-unit slope one clock unit before row `0` (required with `start="known"`; pair with `min_weight=0` to predict row `0`). |

## Check the result

**Inspect final states with `bank.coef()`.** Its `term` column reports `level` and `trend` (plus `seasonal_0` onward under seasonal Holt-Winters). On a stream with known drift, `trend` under `trend_half_life=inf` should closely track that slope.

**Benchmark your feature-based regression against `holt`.** Run both specs inside one bank with `emit_sigma=True` and compare their `sigma` fields (such as `sigma_y`), or add `seqtest` to test sequentially which model predicts closer ([`holt`'s entry](../models/forecasting-and-trees.md#holt--holts-linear-trend)).

| what you see | what it means | what to do |
|---|---|---|
| `TypeError` when passing `level_half_life` | `holt` names the level decay `half_life`, matching every other model | pass `half_life=` instead of `level_half_life=` |
| `pred_<t>` is null on row `0` despite `start="known"` | `weight_sum` starts at `0`, triggering the default `min_weight` gate | set `min_weight=0` alongside `start="known"` |
| `ValueError` passing `trend_half_life` with `trend=False` | flat exponential smoothing carries no slope to decay | omit `trend_half_life` when `trend=False` |
| `ValueError` pairing `forecast_spans` with `seasonal` or `damping_half_life` | `forecast_spans` applies only to undamped non-seasonal `holt` | omit `forecast_spans`, or forecast seasonal series without it |
| linear extrapolations overshoot on mean-reverting series | undamped trend projects straight indefinitely | add `damping_half_life`, or switch to `ar` |

For repeating seasonal cycles or damped trends, see [Forecast a seasonal series](forecast-a-seasonal-series.md). When you need multi-horizon forecast variances or exogenous features beside a drifting state, switch to `kalman` ([Choose a Kalman drift speed](choose-a-kalman-drift-speed.md)) or `ar` ([Forecast a series from its own past](forecast-a-series-from-its-own-past.md)).

## Next steps

Extend this workflow with related guides and references:

- [Forecast a seasonal series](forecast-a-seasonal-series.md) — enable seasonal Holt-Winters (`seasonal="add"` or `"mul"`), damped trends, or `sarima`.
- [Forecast a series from its own past](forecast-a-series-from-its-own-past.md) — model autoregressive lag dynamics directly with `ar`.
- [`holt` reference](../models/forecasting-and-trees.md#holt--holts-linear-trend) — exact level, trend, seasonal, and `forecast_spans` equations.
- [`holt` output fields](../OUTPUTS.md#holt) — complete list of prediction, forecast, and coefficient fields.
