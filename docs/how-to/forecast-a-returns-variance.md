<!-- kind: how-to -->
# Forecast a return's variance

This how-to is for anyone who sizes a position, sets a risk limit or
standardizes a residual by how large the next return is likely to be. It
fits `garch` to a column of returns, reads each row's variance forecast
from the rows before it, and forecasts the variance of a return several
rows long. It also adds an input known before the return, such as a
scheduled announcement, to the variance equation.

## Prerequisites

These steps need the library and a column of returns:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- A column of returns, or of any residual whose mean is near 0 and whose
  size comes in calm and wild spells, one row a period in
  [clock](../GLOSSARY.md#time) order. For one series per stock, give the
  spec a `group` column, as [Fit one model per
  group](fit-one-model-per-group.md) shows.
- The parameters of
  [`rp.spec.garch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.garch),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#garch--how-large-will-the-next-return-be) gives
  each process's equation and how the first rows are fitted.

## Forecast the next row's variance and a longer return's

`garch` learns the process's parameters one row at a time and reports each
row's variance before it learns the row. It takes no `half_life`: every
row it has learned counts toward the parameters.

1. **Name the returns in `targets`.** Each target is its own series with
   its own parameters.
2. **Choose the process with `vol`.** Keep the default `"garch"`, or give
   `"gjr"` where a fall lifts the next variance more than a rise of the
   same size, as it does in most stock returns.
3. **Give `dist="t"` where the returns have heavy tails** even after
   dividing by their variance. The degrees of freedom are learned.
4. **List the horizons in `forecast_rows`.** `forecast_rows=[5, 20]` adds
   `var_h5_<t>`, the variance of the return 4 rows past this one, and
   `var_sum_h20_<t>`, the variance of the return over the 20 rows from this
   one. A horizon counts rows, not a span of the clock.
5. **Run the query, and read `var_<t>`.** The first rows are null while the
   model gathers a start: `below_warm_rows` for its first 64 rows, then
   `not_identified` until the rows tell a moving variance from a constant
   one.

This code draws 20,000 returns from a GARCH(1,1) whose variance it keeps,
and forecasts each row's variance and the variance over the next 20 rows:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 20,000 returns from a GARCH(1,1) at omega 0.05, alpha 0.08, beta 0.9: persistence 0.98.
rng = np.random.default_rng(7)
n = 20_000
r, var = np.zeros(n), np.zeros(n)
s = 2.5                                             # the long-run variance, 0.05 / (1 - 0.98)
# Each row's return, drawn at the variance the rows before it give.
for i in range(n):
    var[i] = s                                      # row i's true variance, given the rows before it
    r[i] = np.sqrt(s) * rng.standard_normal()
    s = 0.05 + 0.08 * r[i] ** 2 + 0.9 * s
pl.DataFrame({"ret": r, "true_var": var}).write_parquet("returns.parquet")

# 1 to 4. GARCH(1,1) on the returns, with forecasts 5 and 20 rows long.
spec = rp.spec.garch("vol", targets=["ret"], forecast_rows=[5, 20])
out = (
    pl.scan_parquet("returns.parquet").rheon.fit_predict([spec]).collect()
    .select("true_var", pl.col("vol").struct.unnest()).with_row_index("row")
)

# 5. Why the first rows are null, and the forecasts on three rows.
print(out.group_by("withheld_reason").len().sort("len"))
print(out.filter(pl.col("row").is_between(10_000, 10_002)).select("row", "true_var", "var_ret", "var_h5_ret", "var_sum_h20_ret"))
```

```text
shape: (3, 2)
┌─────────────────┬───────┐
│ withheld_reason ┆ len   │
│ ---             ┆ ---   │
│ cat             ┆ u32   │
╞═════════════════╪═══════╡
│ below_warm_rows ┆ 64    │
│ not_identified  ┆ 1984  │
│ null            ┆ 17952 │
└─────────────────┴───────┘
shape: (3, 5)
┌───────┬───────────┬───────────┬────────────┬─────────────────┐
│ row   ┆ true_var  ┆ var_ret   ┆ var_h5_ret ┆ var_sum_h20_ret │
│ ---   ┆ ---       ┆ ---       ┆ ---        ┆ ---             │
│ u32   ┆ f64       ┆ f64       ┆ f64        ┆ f64             │
╞═══════╪═══════════╪═══════════╪════════════╪═════════════════╡
│ 10000 ┆ 13.025023 ┆ 12.895267 ┆ 12.239079  ┆ 228.840865      │
│ 10001 ┆ 12.327857 ┆ 12.317317 ┆ 11.696412  ┆ 218.846729      │
│ 10002 ┆ 11.145107 ┆ 11.310541 ┆ 10.75087   ┆ 201.427788      │
└───────┴───────────┴───────────┴────────────┴─────────────────┘
```

After its 2,048 rows of start, the model forecast every row. On row 10,000
the variance stood at five times its long-run level of 2.5, so the
forecast 4 rows on is lower, on its way back down. The 20-row sum is the
variance of the 20-row return, the number a 20-day risk limit reads.

This code holds each forecast against the variance the process gives, and
reads the parameters learned:

```python
# The true variance of the 20-row return: the long-run level plus the excess, decaying by 0.98 a row.
truth20 = np.array([np.sum(2.5 + 0.98 ** np.arange(20) * (v - 2.5)) for v in var])
late = out.with_columns(pl.Series("true_sum20", truth20)).filter(pl.col("row") >= 5_000)
for field, truth in (("var_ret", "true_var"), ("var_sum_h20_ret", "true_sum20")):
    print(f"{field}: mean |forecast - truth| / truth {((late[field] - late[truth]).abs() / late[truth]).mean():.3f}")

bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("returns.parquet"))
for term, coef in bank.coef().select("term", "coef").iter_rows():
    print(f"{term}: {coef:.3f}")
```

```text
var_ret: mean |forecast - truth| / truth 0.025
var_sum_h20_ret: mean |forecast - truth| / truth 0.033
omega: 0.043
alpha: 0.073
beta: 0.908
```

Both forecasts are within about 3% of the truth, and the parameters are
near the planted 0.05, 0.08 and 0.9.

## Add an input known before the return

An input in the variance equation, GARCH-X, lets a known event lift the
variance on its own row, where the plain process would learn of it only
from the return after. The equation becomes `s_t = ω + π·x_t + α e²_{t−1}
+ β s_{t−1}`, with `π` learned beside the rest.

1. **Give the input in `features`.** The row's own value is read, so the
   value must be known before the row's return: an announcement calendar,
   or a measure of the day before shifted down one row with
   `pl.col("x").shift(1)`.
2. **Keep the input at 0 or above under `"garch"` and `"gjr"`.** Its `π` is
   held at 0 or above too, so the variance stays positive. A row with an
   input below 0 is withheld as `feature_negative` and learned as a row of
   weight 0. Under `"egarch"` an input of any sign is read.

This code plants an announcement on one day in twenty that adds 2.0 to that
day's variance, and fits the returns with and without it:

```python
# Returns whose variance rises by 2.0 on announcement days, known in advance.
rng = np.random.default_rng(8)
news = (rng.random(n) < 0.05).astype(float)
r, var = np.zeros(n), np.zeros(n)
s_prev, r_prev = 2.5, 0.0
# Each row's variance, raised on an announcement day, and its return.
for i in range(n):
    var[i] = 0.05 + 2.0 * news[i] + 0.08 * r_prev ** 2 + 0.9 * s_prev
    r[i] = np.sqrt(var[i]) * rng.standard_normal()
    s_prev, r_prev = var[i], r[i]
pl.DataFrame({"ret": r, "news": news, "true_var": var}).write_parquet("news.parquet")

# 1 and 2. The plain process, and the process with the announcement as an input.
specs = [rp.spec.garch("plain", targets=["ret"]), rp.spec.garch("with_news", targets=["ret"], features=["news"])]
out = pl.scan_parquet("news.parquet").rheon.fit_predict(specs).collect().with_row_index("row").filter(pl.col("row") >= 5_000)

# Each fit's error against the true variance, on announcement days and on the rest.
for name in ("plain", "with_news"):
    err = (out[name].struct.field("var_ret") - out["true_var"]).abs() / out["true_var"]
    print(f"{name}: announcement days {err.filter(out['news'] == 1).mean():.3f}, other days {err.filter(out['news'] == 0).mean():.3f}")
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("news.parquet"))
print(bank.coef().filter(term="pi_news").select("spec", "term", "coef"))
```

```text
plain: announcement days 0.256, other days 0.125
with_news: announcement days 0.016, other days 0.020
shape: (1, 3)
┌───────────┬─────────┬──────────┐
│ spec      ┆ term    ┆ coef     │
│ ---       ┆ ---     ┆ ---      │
│ str       ┆ str     ┆ f64      │
╞═══════════╪═════════╪══════════╡
│ with_news ┆ pi_news ┆ 2.072051 │
└───────────┴─────────┴──────────┘
```

The plain process misses each announcement by a quarter of its variance,
and its parameters, bent to fit those days, miss the others by an eighth.
With the input, `π` lands near the planted 2.0 and both errors fall to 2%.

## Check the result

**Read `zscore_<t>`, the return over the square root of its forecast.**
Where the forecasts are right, its square averages 1, and about 5% of rows
lie past ±1.96 under normal innovations:

```python
z = late["zscore_ret"]
print(f"mean of zscore squared {(z ** 2).mean():.3f}; share past 1.96 {(z.abs() > 1.96).mean():.4f}")
```

```text
mean of zscore squared 0.996; share past 1.96 0.0494
```

| what you see | what it means | what to do |
|---|---|---|
| `var_<t>` null on the first thousands of rows, `not_identified` | the start's rows do not yet tell a moving variance from a constant one | wait; on returns with no clustering it waits for good, and a constant variance, such as `ewm_moments`' or `realized`'s, fits them |
| `withheld_reason` `not_converged` | the start's fit has not reached its optimum | wait for more rows; the start fits again once as many new rows have come as it held |
| the mean of `zscore_<t>` squared well above 1 | the variance is forecast too small, often on an event the process cannot see | add the event as an input in `features` |
| more rows past ±1.96 than 5%, with the mean square near 1 | the innovations have heavier tails than a normal | give `dist="t"` |
| an error that `half_life` is refused | `garch` weighs every row it has learned | leave `half_life` out |

Every parameter, among them `warm_rows`, `variance_targeting` and
`max_state_bytes`, is in `garch`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.garch),
and each field in [OUTPUTS.md](../OUTPUTS.md#garch). [Measure realized
variance and jumps](measure-realized-variance-and-jumps.md) measures the
variance a day held from its intraday returns.
