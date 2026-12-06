<!-- kind: how-to -->
# Forecast a seasonal series

This how-to is for anyone who predicts the next value of a series with a
cycle, such as an hourly load with a daily shape or a daily count with a
weekly one. It fits `sarima`, a seasonal ARIMA estimated as the stream
runs, which differences the series by the season and models what is left,
and compares it with an autoregression that reads the season's lag alone.

## Prerequisites

These steps need the library and the series:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- The series as a column, one row a slot of the season, such as an hour,
  in [clock](../GLOSSARY.md#time) order. On a temporal clock, `spacing`
  says how long a slot is.
- The length of the season in slots, such as 24 for a day of hours.
- The parameters of
  [`rp.spec.sarima`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sarima),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#sarima--seasonal-arima-estimated-online) gives
  how its start is fitted and how it filters after.

## Fit a seasonal ARIMA

`sarima` takes statsmodels' `SARIMAX` orders. It buffers the first slots,
fits them by likelihood, and from then on steps its parameters one row at
a time by recursive prediction error. It takes no `half_life`: every
learned row counts alike.

1. **Give `seasonal_order=(P, D, Q, s)`** with `s` the season's length.
   `D=1` takes the difference with the same slot one season back, which
   removes a fixed shape. `Q=1` lets that shape drift.
2. **Give `order=(p, d, q)` for what the season leaves.** `p=1` reads the
   last slot's departure from its shape. `d=1` is for a level that wanders
   as well.
3. **Give `spacing` on a temporal clock,** such as `spacing="1h"`, so a
   missing hour is a hole and the season stays aligned. Without a clock a
   slot is a row.
4. **Run the query, and read `pred_<t>`.** It is null while the start
   buffers and fits: `below_warm_rows`, then `not_converged` or
   `not_identified` until the start's parameters are fitted and their
   standard errors are under `max_se`.

This code makes 4,000 hours of a level of 20, a daily shape, and a
departure from the shape that carries 0.7 of itself into the next hour. It
fits an AR(2), an autoregression with the same hour of the day before as a
third lag, and a seasonal ARIMA:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 4,000 hours: a level of 20, a daily shape, and an AR(1) departure at 0.7 with noise of variance 1.
rng = np.random.default_rng(4)
n = 4_000
hour = np.arange(n) % 24
shape = 3.0 * np.sin(2 * np.pi * hour / 24) + 1.5 * np.cos(4 * np.pi * hour / 24)
departure = np.zeros(n)
for i in range(1, n):
    departure[i] = 0.7 * departure[i - 1] + rng.standard_normal()
pl.DataFrame({"y": 20.0 + shape + departure}).write_parquet("hourly.parquet")

# 1 and 2. The last two hours; the last two and the same hour the day before; a seasonal ARIMA.
inf = float("inf")
specs = [
    rp.spec.ar("ar", targets=["y"], lags=2, half_life=inf),
    rp.spec.ar("ar_day", targets=["y"], lags=[1, 2, 24], half_life=inf),
    rp.spec.sarima("sarima", targets=["y"], order=(1, 0, 0), seasonal_order=(0, 1, 1, 24)),
]
out = pl.scan_parquet("hourly.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# 4. Each fit's first prediction, and its mean squared error from hour 1,000 on.
late = out.filter(pl.col("row") >= 1_000)
for spec in ("ar", "ar_day", "sarima"):
    first = out[spec].struct.field("pred_y").is_not_null().arg_max()
    print(f"{spec}: first prediction at row {first}, mean squared error {(late[spec].struct.field('resid_y') ** 2).mean():.3f}")
```

```text
ar: first prediction at row 6, mean squared error 1.524
ar_day: first prediction at row 29, mean squared error 1.337
sarima: first prediction at row 132, mean squared error 1.062
```

The noise's variance, 1, is the floor. The AR(2) reads the shape only
through the last two hours, and errs half again above it. The lag of a
day before helps, but an autoregression cannot both remove the shape and
keep the departure. The seasonal ARIMA does both, and errs 6% above the
floor once its start is fitted at row 132.

## Read the parameters

**Read them with `bank.coef()`,** named as statsmodels names them.

```python
bank = rp.ModelBank(specs[2:])
bank.fit(pl.scan_parquet("hourly.parquet"))
for term, coef in bank.coef().select("term", "coef").iter_rows():
    print(f"{term}: {coef:.3f}")
```

```text
ar.L1: 0.703
ma.S.L24: -0.872
sigma2: 1.100
```

`ar.L1` is near the planted 0.7. A seasonal moving average near −1, as
`ma.S.L24` is here, says the shape hardly drifts: the difference by the
day and the moving average almost cancel. Where it reads near 0 instead,
the shape moves from day to day.

## Check the result

**Compare the mean of `resid_<t>` squared with the `sigma2` the fit
reports.** Where the orders fit the series, the two are close, as 1.06
and 1.10 are here.

| what you see | what it means | what to do |
|---|---|---|
| `pred_<t>` null for hundreds of rows, `not_identified` | a standard error of the start's fit is past `max_se`, often for an order the series does not hold | lower an order, or give a larger `max_se` to accept a rougher start |
| `withheld_reason` `on_bound` | the start's fit sits on a unit root | difference the series, with `d=1` or `D=1`, or add a constant feature for its mean |
| the season misaligned after a missing hour | without `spacing`, a slot is a row | give `spacing` on a temporal clock |
| errors well above `sigma2` | the season's length or the orders do not fit the series | check the season's length with [Find the periods in a series](find-the-periods-in-a-series.md), or the cycles the errors still hold with [Find what a model misses](find-what-the-model-misses.md#find-a-cycle-the-residuals-still-hold) |

A model fitted offline with statsmodels can be run online by giving its
parameters as `params`. Every parameter is in `sarima`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sarima),
and each field in [OUTPUTS.md](../OUTPUTS.md#sarima). [Follow a level that
moves](follow-a-level-that-moves.md#let-sarima-difference-a-seasonal-series)
lets `sarima` difference a level that wanders, and [Forecast a series from
its own past](forecast-a-series-from-its-own-past.md) fits a series with
no season. [Make seasonal features](make-seasonal-features.md) gives a
linear model the cycle as features instead.
