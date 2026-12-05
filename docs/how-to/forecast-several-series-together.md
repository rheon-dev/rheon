<!-- kind: how-to -->
# Forecast several series together

This how-to is for anyone who forecasts series that drive each other,
such as an interest rate and a credit spread, and wants to know which one
leads. It fits `vector_ar`, a vector autoregression that predicts each
series from the last values of all of them. It tests on every row
whether one series' past predicts another (Granger causality), and reads
how a shock to one series spreads to the others.

## Prerequisites

These steps need the library and the series:

- rheon installed with Polars, and numpy for the recipe, which builds
  its own data and saves it to a parquet file.
- The series as columns of one frame, one row a step, in
  [clock](../GLOSSARY.md#time) order. The model learns nothing from a row
  with any series null.
- [`ar`](../MODELS.md#ar--an-autoregression-on-the-targets-own-past), the
  autoregression of each series on its own past, which the recipe fits
  beside `vector_ar`. [Forecast a series from its own
  past](forecast-a-series-from-its-own-past.md) shows how to fit it.
- The parameters of
  [`rheon.spec.vector_ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.vector_ar)
  and of
  [`ModelBank.vector_ar`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.vector_ar),
  which their docstrings define. The entry in
  [MODELS.md](../MODELS.md#vector_ar--a-vector-autoregression-with-granger-tests)
  gives the update equations.

## Fit the series together and choose the order

`vector_ar` regresses each row of every series on the last `lags` values
of all of them, by exponentially weighted least squares, and predicts the
row before it learns it. It keeps the series' last values itself, so the
query needs no lag columns. With no decay its coefficients are
statsmodels' `VAR` on the same rows.

1. **Name the series in `targets`.**
2. **Give `lags` the most lags you would consider,** and `select="bic"`
   to choose the order on each solve. `"aic"` keeps more lags.
3. **Give `half_life`:** `float("inf")` for a fit of the whole history,
   or a number of rows for relations that drift.
4. **Run it beside `ar` on the same series,** and compare each series'
   error. Where one series' past predicts another, `vector_ar` errs less
   on that one.

This code draws 3,000 rows of two series: a rate that follows its own
past, and a spread that follows its own past and the rate's last two
values:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# rate = 0.6 rate[-1] + noise; spread = 0.3 spread[-1] + 0.5 rate[-1] + 0.2 rate[-2] + noise.
rng = np.random.default_rng(27)
n = 3_000
rate, spread = np.zeros(n), np.zeros(n)
for t in range(2, n):
    rate[t] = 0.6 * rate[t - 1] + rng.standard_normal()
    spread[t] = 0.3 * spread[t - 1] + 0.5 * rate[t - 1] + 0.2 * rate[t - 2] + rng.standard_normal()
pl.DataFrame({"rate": rate, "spread": spread}).write_parquet("pair.parquet")

# 1 to 4. Each series on its own past, and both on both pasts, each choosing its order up to 6 lags.
inf = float("inf")
specs = [
    rp.spec.ar("own", targets=["rate", "spread"], lags=6, select="bic", half_life=inf),
    rp.spec.vector_ar("joint", targets=["rate", "spread"], lags=6, select="bic", half_life=inf,
                      causality=[{"caused": "spread", "causing": "rate"}, {"caused": "rate", "causing": "spread"}]),
]
out = pl.scan_parquet("pair.parquet").rheon.fit_predict(specs).collect()

# Each series' mean squared error after row 100, under each spec.
for spec in ("own", "joint"):
    errors = [(out[spec].struct.field(f"resid_{t}").slice(100) ** 2).mean() for t in ("rate", "spread")]
    print(f"{spec}: rate {errors[0]:.2f}, spread {errors[1]:.2f}")
print(f"order chosen on the last row: {out['joint'][-1]['order']}")
```

```text
own: rate 1.07, spread 1.42
joint: rate 1.07, spread 0.96
order chosen on the last row: 2
```

Both specs err about 1.07 on the rate, near its noise's variance of 1.
Only the joint fit forecasts the spread that well, since it reads the
rate's last values. BIC chose the planted 2 lags.

## Test which series leads

Each test in `causality` asks whether the lags of the `causing` series
enter the equations of the `caused` ones. It writes a statistic and a
p-value on every row, read at the last solve before the row.

1. **List the tests in `causality`,** each a dict
   `{"caused": ..., "causing": ...}`. The recipe above tests both
   directions.
2. **Read `causality<i>_p` on the rows you report,** `i` the test's place
   in the list. A small p-value says the causing series' past predicts
   the caused one beyond its own past.

This code prints both tests' p-values at three rows:

```python
for row in (100, 500, n - 1):
    r = out["joint"][row]
    print(f"row {row}: rate leads spread p = {r['causality0_p']:.1e}, spread leads rate p = {r['causality1_p']:.2f}")
```

```text
row 100: rate leads spread p = 6.3e-08, spread leads rate p = 0.31
row 500: rate leads spread p = 5.9e-45, spread leads rate p = 0.14
row 2999: rate leads spread p = 1.1e-284, spread leads rate p = 0.29
```

The rate's lead is plain by row 100, and its p-value falls as rows
arrive. The spread's p-value stays large, as nothing was planted in that
direction.

## Read how a shock spreads

`bank.vector_ar()` reads what the fit implies beyond its next row, from
the fit as it stands after the last row the bank learned: the impulse
responses, the forecast-error variance decomposition, and whether the
process is stable.

1. **Fit a bank on the series,** with the `vector_ar` spec.
2. **Read `table="irf"`** for how each series responds, `period` rows
   later, to a unit shock to another.
3. **Read `table="fevd"`** for the share of each series' forecast-error
   variance, `horizon` rows ahead, that each series' shock accounts for.
4. **Read `table="stability"`.** A process whose roots all have a modulus
   below 1 is stable, and its responses die out.

```python
# 1. The joint spec, fitted on every row.
bank = rp.ModelBank([specs[1]])
bank.fit(pl.scan_parquet("pair.parquet"))

# 2. The spread's response to a unit shock to the rate.
irf = bank.vector_ar(table="irf", steps=4).filter(response="spread", impulse="rate")
print("spread after a rate shock:", ", ".join(f"{v:.2f}" for v in irf["value"]))

# 3. The shares of the spread's variance 10 rows ahead.
fevd = bank.vector_ar(table="fevd", steps=10).filter(horizon=10, response="spread")
print("spread's variance 10 rows ahead:", ", ".join(f"{s} {v:.0%}" for s, v in fevd.select("shock", "share").rows()))

# 4. The largest root's modulus, and whether every root is inside the unit circle.
roots = bank.vector_ar(table="stability")
print(f"largest modulus {roots['modulus'][0]:.2f}, stable: {roots['stable'][0]}")
```

```text
spread after a rate shock: 0.00, 0.48, 0.62, 0.48, 0.31
spread's variance 10 rows ahead: rate 50%, spread 50%
largest modulus 0.50, stable: True
```

A shock to the rate reaches the spread a row later, peaks the row after,
and dies out. Ten rows ahead, half the spread's forecast-error variance
comes from shocks to the rate.

## Check the result

**Compare each series' error under `vector_ar` with its error under
`ar`.** A series that no other drives errs about the same under both. One
that another drives errs less under `vector_ar`. **Read the Granger
p-values on several rows,** not one: a lead that is real stays small.

| what you see | what it means | what to do |
|---|---|---|
| `pred_<t>` null on the first rows | the lags fill, then the fit waits until it is identified and its estimation error is no larger than the noise | nothing |
| `pred_<t>` null for a few rows after a gap | a session change or a gap past `gap_cap` empties the lags, since the rows on either side are not adjacent | nothing; the next `lags` learned rows refill them |
| `vector_ar` errs more than `ar` on every series | no series drives another, and the joint fit pays for coefficients it does not need | use `ar` |
| the series are missing on different rows | `vector_ar` learns nothing from a row with any series null | use `ar`, whose targets each keep their own series |
| an error that `select` or `causality` needs `ridge` 0 | the criteria and the tests are least squares' | leave `ridge` out |
| `table="stability"` reads `stable` false | a root is on or outside the unit circle, so a shock does not die out | difference the series first: fit their changes from one row to the next |

Every parameter is in `vector_ar`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.vector_ar),
whose Notes measure the tests' size under decay, and every table in
[`ModelBank.vector_ar`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.vector_ar)'s.
[Find which series leads](find-which-series-leads.md) reads the lead
between two columns from their lagged correlations instead.
