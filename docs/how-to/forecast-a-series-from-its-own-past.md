<!-- kind: how-to -->
# Forecast a series from its own past

This how-to is for anyone who predicts the next value of a series, such as
an hourly load or a daily spread, from its last values, and does not know
how many of them matter. It fits `ar`, an autoregression that keeps each
target's last values itself, so no lag columns are built in the query,
and lets it choose the number of lags as the stream runs.

## Prerequisites

These steps need the library and the series:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- The series as a column, one row a step in
  [clock](../GLOSSARY.md#time) order. For one series per group, give the
  spec a `group` column, as [Fit one model per
  group](fit-one-model-per-group.md) shows.
- The parameters of
  [`rp.spec.ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ar),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#ar--an-autoregression-on-the-targets-own-past)
  gives the update.

## Fit the lags and choose how many

`ar` regresses each row's target on the target's own last values, by
exponentially weighted least squares, and predicts the row before it
learns it. Under `select`, it fits every order from 0 lags to `lags` on
the same rows after each learned row, and predicts from the order an
information criterion picks.

1. **Name the series in `targets`.** Each target is its own series, with
   its own lags and fit.
2. **Give `lags` the most lags you would consider,** such as 10, or a list
   such as `[1, 2, 24]` for an hourly series with a daily lag.
3. **Give `select="bic"` to choose the order on each row.** `"aic"` keeps
   more lags, and `"hqic"` sits between the two.
4. **Give `half_life`:** `float("inf")` for a fit of the whole history, or
   a number of rows for dynamics that drift.
5. **Add `features` for inputs known at the row,** such as a calendar
   column. Their coefficients follow the lags'.
6. **Run the query, and read `pred_<t>`.** It is null until the target
   has as many values as its largest lag, and its fit is defined.

This code draws 3,000 rows of an AR(2), and fits it with 10 lags, with 10
lags under `select="bic"`, and with the true 2:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# y = 2 + 0.6 y[-1] - 0.3 y[-2] + noise of variance 1.
rng = np.random.default_rng(3)
y = [5.0, 5.0]
for e in rng.standard_normal(3_000):
    y.append(2.0 + 0.6 * y[-1] - 0.3 * y[-2] + e)
pl.DataFrame({"y": y}).write_parquet("series.parquet")

# 1 to 4. Every lag up to 10, the order BIC chooses up to 10, and the true order.
inf = float("inf")
specs = [
    rp.spec.ar("all_10", targets=["y"], lags=10, half_life=inf),
    rp.spec.ar("bic", targets=["y"], lags=10, select="bic", half_life=inf),
    rp.spec.ar("true_2", targets=["y"], lags=2, half_life=inf),
]
out = pl.scan_parquet("series.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# 6. Each fit's mean squared error on rows 20 to 199, and on the rows after.
for spec in ("all_10", "bic", "true_2"):
    resid = out[spec].struct.field("resid_y")
    early, late = resid.filter(out["row"].is_between(20, 199)), resid.filter(out["row"] >= 200)
    print(f"{spec}: rows 20-199 {(early ** 2).mean():.3f}, rows 200 on {(late ** 2).mean():.3f}")
```

```text
all_10: rows 20-199 1.256, rows 200 on 1.015
bic: rows 20-199 1.074, rows 200 on 1.009
true_2: rows 20-199 1.047, rows 200 on 1.009
```

On the early rows, the fit of every lag errs a quarter above the noise's
variance of 1, since its eight useless coefficients are still noisy. The
chosen order errs nearly as little as the true one. Once the rows are
many, every fit is near 1.

## Read the chosen order

**Read the coefficients with `bank.coef()`.** Under `select`, each lag
past the chosen order reads 0.

```python
bank = rp.ModelBank(specs[1:2])
bank.fit(pl.scan_parquet("series.parquet"))
print(", ".join(f"{term} {coef:.3f}" for term, coef in bank.coef().select("term", "coef").iter_rows()))
```

```text
intercept 2.008, lag1 0.612, lag2 -0.307, lag3 0.000, lag4 0.000, lag5 0.000, lag6 0.000, lag7 0.000, lag8 0.000, lag9 0.000, lag10 0.000
```

BIC chose 2 lags, and their coefficients are near the planted 0.6 and
−0.3.

## Check the result

**Compare the mean of `resid_<t>` squared with the series' own variance.**
A fit that forecasts the series errs by less than its variance, and by
its noise's variance once it is right.

| what you see | what it means | what to do |
|---|---|---|
| `pred_<t>` null for a few rows after a session change or a gap | the lags were emptied, since the rows on either side are not adjacent; the fit is kept | nothing; the next `max(lags)` values refill them |
| an hourly series whose lag 24 reads the wrong hour after a missing row | a lag counts learned rows, not hours | give `spacing="1h"` on a temporal clock, so a lag is that many hours and a missing hour is a hole |
| the chosen order at `lags` on most rows | the series holds more lags than you allowed | increase `lags`, or add the season's lag to a list |
| an error that `select` needs `ridge` 0 | the criteria compare least-squares fits | leave `ridge` out |

Every parameter is in `ar`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ar),
and each field in [OUTPUTS.md](../OUTPUTS.md#ar). For a series with a
season, [Forecast a seasonal series](forecast-a-seasonal-series.md) fits a
seasonal ARIMA.
