<!-- kind: how-to -->
# Forecast a seasonal series

Predict the next value of a series with a repeating cycle, such as hourly load with a daily shape or daily volume with a weekly pattern. Choose between two built-in seasonal models depending on your dynamics:

- **`sarima`** fits a seasonal ARIMA (`SARIMAX`) online by maximum likelihood and recursive prediction error. Use it when non-seasonal residuals show AR or MA autocorrelation, or when exogenous `features` drive the series.
- **Seasonal `holt`** runs additive or multiplicative Holt-Winters smoothing (`seasonal="add"` or `"mul"`) with optional trend damping (`damping_half_life`). Use it for `O(1)` per-row, feature-free seasonal smoothing with explicit half-lives for level, trend, and season.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipes (which build and save their own Parquet input).
- Your series in a column ordered by its [clock](../GLOSSARY.md#time), one row per seasonal slot (such as one hour). On a temporal clock, set `spacing` on `sarima` or `period` on `holt` to define the slot width.
- The cycle length in slots, such as `24` for hourly daily seasonality.
- Familiarity with [`rp.spec.sarima`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sarima) and [`rp.spec.holt`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.holt), plus their equations in [MODELS.md](../models/forecasting-and-trees.md#sarima--seasonal-arima-estimated-online) and [Holt's linear trend](../models/forecasting-and-trees.md#holt--holts-linear-trend).

## Fit a seasonal ARIMA

`sarima` uses statsmodels' `SARIMAX` parameterization. It buffers initial slots to fit a maximum-likelihood start, then steps parameters one row at a time via recursive prediction error. Without a `half_life`, every learned row carries equal weight. Give one when the dynamics drift: the start then fits the decayed likelihood, and each step weighs the row by its share of the decayed weight, as recursive prediction error under exponential decay does.

1. **Set `seasonal_order=(P, D, Q, s)`** where `s` is the cycle length in slots. Setting `D=1` removes a fixed seasonal pattern by differencing against the same slot one cycle ago, and `Q=1` lets that pattern drift over time.
2. **Set `order=(p, d, q)` for the non-seasonal dynamics.** Setting `p=1` models autocorrelation in the departure from the seasonal pattern, and `d=1` differences a wandering level.
3. **Pass `spacing` on a temporal clock** (such as `spacing="1h"`) so missing hours leave holes instead of shifting the cycle phase. Without a clock, each row advances one slot.
4. **Run the query and read `pred_<t>`.** Predictions stay null during startup: first `below_warm_rows`, then `not_converged` or `not_identified` until parameter standard errors drop below `max_se`.

This recipe simulates `4,000` hours with a baseline level of `20`, a daily seasonal wave, and an AR(1) departure (`0.7` persistence, noise variance `1`). It compares a plain AR(2), an `ar` model adding the 24-hour seasonal lag, and `sarima`:

<details>
<summary>Generate synthetic input data (<code>hourly.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 4,000 hours: level 20, daily wave, and AR(1) departure (0.7) with unit-variance noise.
rng = np.random.default_rng(4)
n = 4_000
hour = np.arange(n) % 24
shape = 3.0 * np.sin(2 * np.pi * hour / 24) + 1.5 * np.cos(4 * np.pi * hour / 24)
departure = np.zeros(n)
for i in range(1, n):
    departure[i] = 0.7 * departure[i - 1] + rng.standard_normal()
pl.DataFrame({"y": 20.0 + shape + departure}).write_parquet("hourly.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Compare AR(2), AR with daily lag 24, and seasonal ARIMA in one pass.
inf = float("inf")
specs = [
    rp.spec.ar("ar", targets=["y"], lags=2, half_life=inf),
    rp.spec.ar("ar_day", targets=["y"], lags=[1, 2, 24], half_life=inf),
    rp.spec.sarima("sarima", targets=["y"], order=(1, 0, 0), seasonal_order=(0, 1, 1, 24)),
]
out = pl.scan_parquet("hourly.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# Compare first ready row and mean squared error from hour 1,000 onward.
late = out.filter(pl.col("row") >= 1_000)
for spec in ("ar", "ar_day", "sarima"):
    first = out[spec].struct.field("pred_y").is_not_null().arg_max()
    print(f"{spec}: first prediction at row {first}, mean squared error {(late[spec].struct.field('resid_y') ** 2).mean():.3f}")
```

```text
ar: first prediction at row 10, mean squared error 1.524
ar_day: first prediction at row 34, mean squared error 1.337
sarima: first prediction at row 132, mean squared error 1.027
```

The irreducible noise variance is `1`. The plain AR(2) sees only the previous two hours and misses the daily shape (`1.524` MSE). Adding lag 24 helps (`1.337`), but a single AR equation cannot cleanly separate seasonal differencing from short-term persistence. `sarima` starts predicting at row `132` and brings MSE to `1.027`, within 3% of the noise floor.

## Read the parameters

**Inspect fitted `sarima` terms with `bank.coef()`.** Term names match statsmodels' `SARIMAX` naming:

```python
# Fit the sarima spec and print each estimated parameter.
bank = rp.ModelBank(specs[2:])
bank.fit(pl.scan_parquet("hourly.parquet"))
for term, coef in bank.coef().select("term", "coef").iter_rows():
    print(f"{term}: {coef:.3f}")
```

```text
ar.L1: 0.703
ma.S.L24: -0.941
sigma2: 1.070
```

`ar.L1` recovers the planted `0.7` persistence. Because `ma.S.L24` sits close to `−1`, the seasonal difference and seasonal moving average nearly cancel, indicating a stable daily shape. Values closer to `0` indicate a seasonal shape that shifts from cycle to cycle.

## Fit seasonal Holt-Winters with `holt`

When you want explicit smoothing half-lives, multiplicative seasonality, or a damped trend without maximum-likelihood optimization, use `rp.spec.holt` with `seasonal="add"` or `seasonal="mul"`. From given starting states on unit-weighted row clocks, it reproduces statsmodels' `ExponentialSmoothing` recursion operation for operation while supporting arbitrary clocks and weights.

1. **Choose `seasonal="add"` or `seasonal="mul"` and set `seasonal_periods`.** Use `"add"` when seasonal swings have constant amplitude. Use `"mul"` when swings scale proportionally with the level (every target value must stay strictly positive, or the row is tagged `target_not_positive` and skipped for learning).
2. **Set `half_life`, `trend_half_life`, and `seasonal_half_life`.** Setting `seasonal_half_life=float("inf")` freezes seasonal factors at their starting values. On a temporal clock, pass `period` (such as `period="1d"`) so each of the `seasonal_periods` slots covers `period / seasonal_periods`.
3. **Optionally damp the trend with `damping_half_life`.** Damping multiplies the carried trend by `0.5 ** (1 / damping_half_life)` per clock unit so long extrapolations level off rather than diverging.
4. **Choose `start="heuristic"` or `start="known"`.** Seasonal and damped `holt` forms require one of these two starts. `start="heuristic"` fits initial states from the first five seasons (withholding them as `below_warm_rows` or `below_min_weight`), while `start="known"` starts immediately from `initial_level`, `initial_trend`, and `initial_seasonal`. `holt` reads a known start as the state of a fit that has run for a long time on rows like the ones to come. It reads a heuristic one as an estimate from the rows it held, so its gains begin larger and settle over a few half-lives. The rows set their own rate and unit of weight, and several rows in one bucket each count.

This recipe fits additive damped Holt-Winters and multiplicative Holt-Winters on `hourly.parquet` (where `y` stays strictly positive) and inspects the learned seasonal terms:

```python
# Compare additive damped Holt-Winters and multiplicative Holt-Winters on hourly.parquet.
hw_specs = [
    rp.spec.holt(
        "hw_add", targets=["y"],
        half_life=12.0, trend_half_life=48.0,
        seasonal="add", seasonal_periods=24, seasonal_half_life=168.0,
        damping_half_life=24.0, start="heuristic",
    ),
    rp.spec.holt(
        "hw_mul", targets=["y"],
        half_life=12.0, trend=False,
        seasonal="mul", seasonal_periods=24, seasonal_half_life=168.0,
        start="heuristic",
    ),
]
hw_bank = rp.ModelBank(hw_specs)
hw_out = pl.concat(hw_bank.fit_predict_batches(pl.scan_parquet("hourly.parquet"))).with_row_index("row")
hw_late = hw_out.filter(pl.col("row") >= 1_000)

# Read out-of-sample MSE and confirm that coef() lists level, trend, and 24 seasonal slots.
for name in ("hw_add", "hw_mul"):
    mse = (hw_late[name].struct.field("resid_y") ** 2).mean()
    n_terms = hw_bank.coef().filter(spec=name).height
    print(f"{name}: mean squared error {mse:.3f}, terms {n_terms}")
```

`hw_add` reports `level`, `trend`, and `seasonal_0` through `seasonal_23` (`26` terms), which you can inspect or feed directly into `start="known"` on a subsequent run. See [Choose Holt's smoothing](choose-holts-smoothing.md) for tuning level and trend half-lives and configuring `start="known"`.

## Key parameters

Configure seasonal ARIMA orders, slot spacing, Holt-Winters smoothing half-lives, and initialization modes with these parameters:

| parameter | default | effect |
|---|---|---|
| `order` / `seasonal_order` (`sarima`) | required / `None` | Non-seasonal `(p, d, q)` and seasonal `(P, D, Q, s)` orders matching statsmodels `SARIMAX` (set `D=1` to difference one cycle back). |
| `spacing` (`sarima`) | `1` | Width of one seasonal slot in clock units; required on a temporal clock so missing slots preserve cycle phase. |
| `max_se` / `params` (`sarima`) | `0.1` / `None` | Startup identification standard-error ceiling (`max_se`), or an explicit pre-fitted parameter vector (`params`) skipping startup estimation. |
| `seasonal` / `seasonal_periods` (`holt`) | `None` / `None` | `"add"` for constant-amplitude swings or `"mul"` for level-proportional swings across `seasonal_periods` slots per cycle. |
| `seasonal_half_life` / `damping_half_life` (`holt`) | `None` / `inf` | Decay half-life for seasonal factors (`inf` freezes them) and trend damping half-life flattening distant extrapolations. |
| `period` / `start` (`holt`) | `m` / `"warm"` | Clock duration of one full cycle (`period`) and initialization (`start="heuristic"` or `"known"`, required for seasonal or damped `holt`). |

## Check the result

**For `sarima`, compare the mean of squared `resid_<t>` against the fitted `sigma2`.** When the orders match the series, the two numbers sit close together (here `1.06` versus `1.10`). For seasonal `holt`, verify that `resid_<t>` drops well below a non-seasonal baseline run in the same bank.

| what you see | what it means | what to do |
|---|---|---|
| `sarima` `pred_<t>` stays null for hundreds of rows with `not_identified` | a startup parameter's standard error exceeds `max_se`, often from over-parameterizing the orders | simplify `order` or `seasonal_order`, or increase `max_se` to accept a noisier start |
| `sarima` `withheld_reason` is `on_bound` | the startup fit hit a unit root | difference the series with `d=1` or `D=1`, or add a constant feature for its mean |
| the seasonal cycle drifts out of phase after a missing hour | without `spacing` (`sarima`) or a clock with `period` (`holt`), each row advances one slot | pass `spacing` on `sarima` or `clock` and `period` on `holt` |
| `holt` tags rows with `target_not_positive` under `seasonal="mul"` | a target value, new level, or seasonal factor dropped to `0` or below | filter or shift non-positive values, or switch to `seasonal="add"` |
| residual errors stay well above `sigma2` | the chosen cycle length or orders do not match the data | identify active cycles with [Find the periods in a series](find-the-periods-in-a-series.md) or check residual cycles in [Find what a model misses](find-what-the-model-misses.md#find-a-cycle-the-residuals-still-hold) |

For non-seasonal autoregression switch to `ar` in [Forecast a series from its own past](forecast-a-series-from-its-own-past.md); when you need multiple overlapping cycles alongside exogenous features in `ewridge` or `kalman`, build Fourier columns in [Make seasonal features](make-seasonal-features.md).

## Next steps

Extend this workflow with these related guides and references:

- [Choose Holt's smoothing](choose-holts-smoothing.md) — tune `half_life`, `trend_half_life`, `forecast_spans`, and `start="known"` on `holt`.
- [Find the periods in a series](find-the-periods-in-a-series.md) — discover unknown cycle lengths online with `spectral`.
- [Follow a level that moves](follow-a-level-that-moves.md#let-sarima-difference-a-seasonal-series) — handle random-walk levels alongside seasonality.
- [`sarima` reference](../models/forecasting-and-trees.md#sarima--seasonal-arima-estimated-online) and [output fields](../OUTPUTS.md#sarima) — online MLE startup, `params` hand-off, and `holt` ([`holt` reference](../models/forecasting-and-trees.md#holt--holts-linear-trend)).
