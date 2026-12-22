<!-- kind: how-to -->
# Follow a level that moves

Keep `pa`, `sgd`, or `sarima` tracking accurately when a target's level drifts steadily, jumps abruptly, or carries a repeating season.

Because `pa` and `sgd` adjust coefficients incrementally on each row, they catch a moving level only as fast as their step cap allows. Increase `pa`'s step cap `c` or difference the target to remove the level. Shorten `sgd`'s `huber_scale_half_life` so Huber gradient clipping adapts rapidly after a level jump. For integrated seasonal series such as hourly power loads, let `sarima` difference both the trend and the season internally.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars (plus NumPy for generating synthetic data). Every example creates its own rows, so none requires [Example data](../EXAMPLE-DATA.md).
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) using `pa`, `sgd` with `loss="huber"`, or `sarima` on a [target](../GLOSSARY.md#the-model-bank-and-what-it-reads) whose level shifts or drifts.

## Give `pa` a larger `c`

`pa` (passive-aggressive regression) takes the smallest coefficient step on each row that brings the prediction within its margin, capped by `c` under the default `mode="pa1"`. Starting from zero coefficients, the default `pa1` cap of 1 moves the intercept by roughly one unit per row, so a target starting far from zero or drifting steadily leaves `pa` lagging behind.

1. **Increase `c` to `10` or higher.**
2. **Run the spec as usual** with `fit_predict` or a query's `rheon.fit_predict`.

Consider a target falling from 1,000 to −1,000 at 0.5 per row (half-life 200 rows, noise 0.3). When the intercept tracks the level alone at `c=1`, it does not catch the target until around row 680. Adding the level as a feature at `c=1` actually overshoots dramatically because steps operate on standardized features (`standardize=True`, the default) before mapping back to raw units. Setting `c=10` with the level feature brings every row within 3 of its target from row 467 onward (shown in [Difference the target for `pa`](#difference-the-target-for-pa)).

**An intercept tracking a steady drift alone still lags by about 2 at any `c`.** Half of that lag comes from `pa`'s margin `eps`, which scales with the target spread `s_y` that the drift itself inflates. Difference the target to eliminate that lag altogether.

## Difference the target for `pa`

**Differencing the target and any drifting features removes the level completely.** The model predicts row-to-row changes, and you reconstruct the predicted level by adding the predicted change to the previous target value.

1. **Compute first differences with Polars' `diff` before the bank**, such as `dy=pl.col("y").diff()` (`y − y.shift(1)`), and difference every drifting feature.
2. **Pass the differenced columns to `targets` and `features`**, such as `targets=["dy"]`.
3. **Reconstruct the level with `with_columns` after the bank** by adding the prior target to the predicted change: `pl.col("y").shift(1) + pl.col("d").struct.field("pred_dy")` (where `d` is the spec name).

This example simulates the falling target from [Give `pa` a larger `c`](#give-pa-a-larger-c) with `level` as a feature, comparing `pa` at the default `c`, at `c=10`, and on first differences. It prints `pred − y` at rows 800 and 1,600 along with the first row after which every prediction stays within 3 of `y`:

<details>
<summary>Generate synthetic input data (<code>falling.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate y falling from 1,000 to -1,000 at 0.5 per row with noise 0.3.
rng = np.random.default_rng(17)
level = np.linspace(1000.0, -1000.0, 4000)
x = rng.normal(size=(4000, 2))
y = level + 2.0 * x[:, 0] - x[:, 1] + 0.3 * rng.normal(size=4000)
pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "level": level, "y": y}).write_parquet("falling.parquet")
```

</details>

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Find the first row from which every subsequent residual stays strictly under 3 (nulls count as misses).
def within_from(miss):
    bad = np.flatnonzero(~(np.abs(miss) < 3.0))
    return int(bad[-1]) + 1 if len(bad) else 0


# Compare pa at default c, at c=10, and on first differences (half-life 200 rows).
common = dict(half_life=200.0, min_weight=10.0)   # withhold predictions until weight reaches 10
runs = {}
# Fit raw levels with the level column included as a feature.
for name, c in [("default", {}), ("c=10", {"c": 10.0})]:
    spec = rp.spec.pa("m", targets=["y"], features=["x0", "x1", "level"], **common, **c)
    out = pl.scan_parquet("falling.parquet").rheon.fit_predict([spec]).collect()
    runs[name] = out["m"].struct.field("pred_y") - out["y"]
# Fit first differences and reconstruct predicted levels after the bank.
diffs = rp.spec.pa("d", targets=["dy"], features=["dx0", "dx1"], **common)
out = (pl.scan_parquet("falling.parquet")
         .with_columns(dy=pl.col("y").diff(), dx0=pl.col("x0").diff(), dx1=pl.col("x1").diff())   # 1. first differences
         .rheon.fit_predict([diffs])                                                              # 2. fit on differences
         .with_columns(read_back=pl.col("y").shift(1) + pl.col("d").struct.field("pred_dy"))      # 3. reconstruct level
         .collect())
runs["differenced"] = out["read_back"] - out["y"]
print("the run       row 800  row 1,600  every row within 3 from row")
for name, miss in runs.items():
    miss = miss.to_numpy().astype(float)
    print(f"{name:<12} {miss[800]:8.2f} {miss[1600]:10.2f}  {within_from(miss)}")
```

```text
the run       row 800  row 1,600  every row within 3 from row
default       1401.96      -2.55  2541
c=10             0.70       1.14  467
differenced     -0.73      -0.05  12
```

At the default `c`, `pa` is still off by 1,402 at row 800 and does not stay within 3 until row 2,541. Increasing `c` to 10 reaches row 467, while differencing tracks within 3 from row 12. See the [`pa` docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pa) (*On a level that moves, give a larger c or difference the target*) for further runs.

## Give `sgd`'s Huber scale a shorter memory

**When a stream can undergo level shifts, set `huber_scale_half_life` to roughly one-fifth of `half_life` or shorter.** Under `loss="huber"`, `sgd` clips each row's gradient at `huber_delta·s`, where `huber_delta` defaults to 1.345 and `s` estimates the residual scale. Under the default `huber_scale="mad"`, `s` tracks the median absolute deviation, so it adapts far more slowly to a level jump than `"rms"` (root mean square). While `s` remains anchored at the old noise level, the intercept can move at most `learning_rate·huber_delta·s` per row, stalling recovery until the median itself shifts ([A level shift: the trade-off a robust scale makes](../explanation/robust-scale.md#a-level-shift-the-trade-off-a-robust-scale-makes)).

1. **Set `huber_scale_half_life` to one-fifth of `half_life` or less**, such as `huber_scale_half_life=100.0` beside `half_life=500.0`. It uses the same [clock units](../GLOSSARY.md#time) as `half_life` and defaults to `half_life` when omitted.
2. **Keep `huber_scale="mad"` (the default)** so the model still resists isolated outliers. Shorter scale memories recover faster after shifts, at the trade-off of widening the clip sooner during sustained outlier bursts.

This example simulates `y = 2x + 0.5ε` with a +20 level jump at row 10,000 and no outliers (fit half-life 500 rows). It compares squared loss, Huber `"rms"`, and Huber `"mad"` at scale half-lives of 500, 100, and 20. For each model, it prints mean absolute error over rows 0–200 and 200–400 post-shift and rows until every 200-row average stays under 1.0 (seeds 2 and 3 agree with seed 1 within 0.06):

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate y = 2x + 0.5*noise with a +20 level shift at row 10,000.
rng = np.random.default_rng(1)
x = rng.standard_normal(14_000)
y = 2.0 * x + 0.5 * rng.standard_normal(14_000)
y[10_000:] += 20.0
pl.DataFrame({"t": np.arange(14_000.0), "x": x, "y": y}).write_parquet("shift.parquet")

# Compare squared loss, Huber rms, and Huber mad with scale half-lives of 500, 100, and 20.
common = dict(targets=["y"], features=["x"], clock="t", gap_cap=10.0, half_life=500.0, learning_rate=0.01)
specs = [rp.spec.sgd("squared", loss="squared", **common),
         rp.spec.sgd("rms", loss="huber", huber_scale="rms", **common),
         rp.spec.sgd("mad", loss="huber", **common),                                  # default scale half-life = 500
         rp.spec.sgd("mad_100", loss="huber", huber_scale_half_life=100.0, **common),  # one-fifth of fit half-life
         rp.spec.sgd("mad_20", loss="huber", huber_scale_half_life=20.0, **common)]
out = pl.scan_parquet("shift.parquet").rheon.fit_predict(specs).collect()
# Measure post-shift MAE and rows until every 200-row window average drops under 1.0.
print("fit      rows 0-200  rows 200-400  rows until under 1.0")
for spec in specs:
    miss = (out[spec["name"]].struct.field("pred_y") - out["y"]).abs().to_numpy()[10_000:]
    averages = np.convolve(miss, np.ones(200) / 200, mode="valid")      # 200-row post-shift moving averages
    until = int(np.flatnonzero(averages >= 1.0)[-1]) + 1 + 200
    print(f"{spec['name']:<8} {miss[:200].mean():10.2f} {miss[200:400].mean():13.2f}  {until}")
```

```text
fit      rows 0-200  rows 200-400  rows until under 1.0
squared        8.67          1.17  418
rms           13.55          2.45  493
mad           19.26         17.33  885
mad_100       15.81          2.99  510
mad_20        10.34          1.41  440
```

At the default 500-row scale half-life, `"mad"` suffers seven times the error of `"rms"` over rows 200–400 (`17.33` vs. `2.45`). Shortening `huber_scale_half_life` to 100 cuts recovery near `"rms"` (`2.99`, under 1.0 by row 510) while retaining MAD robustness.

## Let `sarima` difference a seasonal series

**`sarima` applies both regular and seasonal differencing internally, removing wandering levels and repeating cycles automatically.** It fits statsmodels' `SARIMAX` online: `order=(p, d, q)` takes `d` adjacent differences, and `seasonal_order=(P, D, Q, s)` takes `D` differences separated by period `s`. Each row's `pred_<t>` predicts the next observation from prior observations. Differencing follows the level without a decay; give `half_life` only when the dynamics themselves (its `phi` and `theta`) drift. See [Forecast a seasonal series](forecast-a-seasonal-series.md) for seasonal modeling guidance.

1. **Set `order` and `seasonal_order`**, such as `(0, 1, 1)` and `(0, 1, 1, 24)` (the classic airline model for hourly data with a 24-hour cycle).
2. **Run the query and read `pred_<t>` and `resid_<t>`.** Early rows remain withheld until parameter standard errors fall below `max_se`.

This example generates 4,000 hourly observations combining a random-walk level, a 24-hour sine wave, and unit-variance noise, comparing `sarima` against predicting each hour from 24 hours ago:

```python
import numpy as np

# Simulate 4,000 hours of a random-walk level plus a 24-hour cycle and unit noise.
rng = np.random.default_rng(12)
n = 4_000
hour = np.arange(n)
level = np.cumsum(0.3 * rng.standard_normal(n))
y = level + 5 * np.sin(2 * np.pi * hour / 24) + rng.standard_normal(n)
pl.DataFrame({"hour": hour, "load": y}).write_parquet("load.parquet")

# Fit seasonal ARIMA(0,1,1)(0,1,1,24) and compare MSE against a 24-hour lag baseline.
seasonal = rp.spec.sarima("seasonal", targets=["load"], order=(0, 1, 1), seasonal_order=(0, 1, 1, 24))
out = pl.scan_parquet("load.parquet").rheon.fit_predict([seasonal]).collect()
resid = out["seasonal"].struct.field("resid_load")
naive = out["load"] - out["load"].shift(24)                     # naive 24-hour seasonal persistence baseline
print(f"rows predicted {resid.count()} of {out.height}")
print(f"mean squared error from row 1,000: sarima {(resid[1000:] ** 2).mean():.2f}, the value a day before {(naive[1000:] ** 2).mean():.2f}")
```

```text
rows predicted 3867 of 4000
mean squared error from row 1,000: sarima 1.35, the value a day before 3.82
```

Because irreducible noise has variance 1, `sarima` lands within 0.35 of the noise floor (`1.35`), whereas the 24-hour naive baseline absorbs a full day of level drift (`3.82`).

## Key parameters

Control how fast `pa`, `sgd(loss="huber")`, and `sarima` adapt to shifting levels and cycles with these core parameters:

| parameter | default | effect |
|---|---|---|
| `c` (`pa`) | `1.0` | Caps each step under `mode="pa1"` (or damps it under `"pa2"`); increase to `10.0` or higher on drifting targets. |
| `mode` / `eps` (`pa`) | `"pa1"` / `0.01` | Selects step bounding (`"pa"`, `"pa1"`, `"pa2"`) and dead-zone margin in units of target spread `s_y`. |
| `huber_scale` (`sgd`) | `"mad"` | Residual scale estimator for Huber clipping: `"mad"` resists outliers, while `"rms"` reacts faster to level shifts. |
| `huber_scale_half_life` (`sgd`) | `None` (model `half_life`) | Memory of the Huber residual scale; set roughly one-fifth of `half_life` or shorter so `"mad"` recovers after jumps. |
| `order` / `seasonal_order` (`sarima`) | required / `(0, 0, 0, 0)` | Sets regular differencing `(p, d, q)` and seasonal differencing `(P, D, Q, s)` applied internally. |
| `max_se` (`sarima`) | `0.1` | Maximum parameter standard error required before `sarima` stops withholding early predictions. |

## Check the result

**Measure post-shift error and recovery time on a known shift.** Plant a synthetic drift or jump, or select a historical segment where the level moved sharply. Compute `pred_<target>` minus the target row by row, then compare both post-shift mean absolute error and the row count until average error stays small across each setting.

| what you see | what it means | what to do |
|---|---|---|
| `pa` trails a falling or rising target for hundreds of rows | default `c=1.0` caps intercept steps near one unit per row, and `eps` scales with drift-inflated spread | increase `c` to `10` or higher, or difference the target and drifting features in Polars |
| `pa` overshoots sharply when a level feature is added at `c=1` | standardization maps raw level shifts into large coefficient updates | increase `c` alongside the level feature, or fit on first differences instead |
| `sgd(loss="huber")` stalls after a level jump | `"mad"` residual scale stays pinned at the old noise level and caps every intercept step | set `huber_scale_half_life` to one-fifth of `half_life` or shorter |
| `sarima` emits nulls on opening rows | parameter standard errors have not yet dropped below `max_se` | wait past warm-up, or pass known fixed `params=` if available |

When a drifting level needs exact online regression with state-space noise tracking, switch to `kalman` in [Choose a Kalman drift speed](choose-a-kalman-drift-speed.md); for a univariate local trend without features, see `holt` in [Choose Holt's smoothing](choose-holts-smoothing.md).

## Next steps

Extend this workflow with related guides and references:

- [Choose a Kalman drift speed](choose-a-kalman-drift-speed.md) — track random-walk slopes and levels with `kalman`.
- [Forecast a seasonal series](forecast-a-seasonal-series.md) — compare `sarima`, `holt`, and seasonal features on cyclical series.
- [The robust scale and the refit of the first rows](../explanation/robust-scale.md) — why `"mad"` lags a level jump and how `huber_scale_half_life` trades off recovery against outlier bursts.
- [`pa` and `sgd`](../models/regression.md#pa--passive-aggressive-regression) and [`sarima`](../models/forecasting-and-trees.md#sarima--seasonal-arima-estimated-online) model references — update equations, step caps, and differencing rules.
