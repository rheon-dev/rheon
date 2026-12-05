<!-- kind: how-to -->
# Measure realized variance and jumps

This how-to is for anyone with intraday returns, such as one a minute, who
wants each day's variance measured from them and the rows where the price
jumped flagged as the stream runs. It fits `realized`, which measures the
variance of the returns before each row with and without jumps, and tests
each row for a jump. It also fits `power_variation`, which builds other
sums of returns, such as a realized kernel that holds under noise in the
prices.

## Prerequisites

These steps need the library and the returns:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- A column of log returns of a price sampled at even intervals, in
  [clock](../GLOSSARY.md#time) order, and a column that names each
  [session](../GLOSSARY.md#time), such as the trading day.
- The parameters of
  [`rp.spec.realized`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.realized)
  and
  [`rp.spec.power_variation`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.power_variation),
  which their docstrings define. Their entries in
  [MODELS.md](../MODELS.md#realized--how-much-did-it-move-and-did-it-jump)
  give each measure's formula and its paper.

## Measure each day's variance and flag its jumps

Each measure is a sum over the returns before the row. The realized
variance `rv_<t>` sums their squares, so a jump enters it whole. The
bipower variation `bv_<t>` sums products of neighboring absolute returns,
which a single large return moves little, so it measures the variance
without the jumps.

1. **Name the returns in `targets`.**
2. **Give `session` and `session_gap="reset"`** to sum each day's returns
   on their own. For a measure over a moving window instead, give `window_rows` or
   `window_size`.
3. **Give `half_life=float("inf")`,** so the day's returns all count the
   same.
4. **Give `lm_window_rows` for Lee and Mykland's test of each row's own
   return,** read against the volatility of that many returns before it.
   `lm_alpha`, 0.01 by default, is the test's significance.
5. **Run the query.** Read a day's measures on its last row, and each row's
   `lm_jump_<t>`. `bns_<t>`, Barndorff-Nielsen and Shephard's test of the
   gap between `rv_<t>` and `bv_<t>`, is a standard normal on a day without
   jumps.

This code makes 60 days of 390 one-minute returns, each day at a variance of
its own, and plants one jump of size 1 in ten of the days:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 60 days of 390 returns, each day's variance between 0.5 and 2, and a jump of 1 on ten days.
rng = np.random.default_rng(5)
days, m = 60, 390
day_var = rng.uniform(0.5, 2.0, days)
ret = np.concatenate([np.sqrt(day_var[d] / m) * rng.standard_normal(m) for d in range(days)])
jump_days = rng.choice(days, 10, replace=False)
jump_rows = np.array([d * m + rng.integers(50, 340) for d in jump_days])
ret[jump_rows] += np.sign(rng.standard_normal(10))
pl.DataFrame({"day": np.repeat(np.arange(days), m), "ret": ret}).write_parquet("minutes.parquet")

# 1 to 4. The day's measures, and Lee and Mykland's test of each row against the 60 returns before it.
spec = rp.spec.realized(
    "rv", targets=["ret"], session="day", session_gap="reset", half_life=float("inf"), lm_window_rows=60,
)
out = pl.scan_parquet("minutes.parquet").rheon.fit_predict([spec]).collect().with_row_index("row")
fields = out.select("row", "day", pl.col("rv").struct.unnest())

# 5. Each day's measures on its last row, against the variance of the day's returns before it.
last = fields.group_by("day", maintain_order=True).last().with_columns(
    true_var=pl.Series(day_var * (m - 1) / m), jumped=pl.Series(np.isin(np.arange(days), jump_days)),
)
print(last.group_by("jumped").agg(
    (pl.col("rv_ret") / pl.col("true_var")).mean().alias("rv / truth"),
    (pl.col("bv_ret") / pl.col("true_var")).mean().alias("bv / truth"),
    (pl.col("bns_ret") > 2.33).mean().alias("share with bns past 2.33"),
).sort("jumped"))
flagged = fields.filter(pl.col("lm_jump_ret"))["row"].to_numpy()
print(f"lm_jump: {len(flagged)} rows flagged, {np.isin(jump_rows, flagged).sum()} of the 10 planted jumps among them")
```

```text
shape: (2, 4)
┌────────┬────────────┬────────────┬──────────────────────────┐
│ jumped ┆ rv / truth ┆ bv / truth ┆ share with bns past 2.33 │
│ ---    ┆ ---        ┆ ---        ┆ ---                      │
│ bool   ┆ f64        ┆ f64        ┆ f64                      │
╞════════╪════════════╪════════════╪══════════════════════════╡
│ false  ┆ 1.009928   ┆ 1.006181   ┆ 0.02                     │
│ true   ┆ 1.754538   ┆ 1.151089   ┆ 1.0                      │
└────────┴────────────┴────────────┴──────────────────────────┘
lm_jump: 10 rows flagged, 10 of the 10 planted jumps among them
```

On a day without a jump both measures read the day's variance. On a day
with one, `rv_<t>` reads three quarters more, the jump's square added,
and `bv_<t>` stays within a sixth of it. `bns_<t>` passes its 1% value,
2.33, on every jump day and on one of the 50 others, and `lm_jump_<t>`
names the very rows.

## Measure the variance under noise in the prices

A quoted price carries noise, such as the bid-ask bounce, that the true
price does not. Each return then holds the difference of two noise terms,
so the sum of squares grows with the number of returns, whatever the true
variance. A realized kernel sums the returns' products with their
neighbors too, weighted by a kernel, and the negative products the noise
makes cancel its squares.

1. **Give `power_variation` its terms by name.** `{"powers": [2]}` is the
   sum of squares. `{"kernel": "parzen", "bandwidth": 30}` is the realized
   kernel with Parzen's weights over 30 lags.
2. **Read each term as `<term>_<t>`** on each day's last row.

This code adds noise of standard deviation 0.02 to the log price behind
the returns of 60 days, and measures each day both ways:

```python
# The same kind of days, with noise of 0.02 in each log price.
rng = np.random.default_rng(6)
day_var = rng.uniform(0.5, 2.0, days)
true_ret = np.concatenate([np.sqrt(day_var[d] / m) * rng.standard_normal(m) for d in range(days)])
noise = 0.02 * rng.standard_normal(days * m)
pl.DataFrame({"day": np.repeat(np.arange(days), m), "ret": true_ret + np.diff(noise, prepend=0.0)}).write_parquet("noisy.parquet")

# 1. The sum of squares, and the realized kernel at 30 lags.
terms = {"rv": {"powers": [2]}, "rk": {"kernel": "parzen", "bandwidth": 30}}
spec = rp.spec.power_variation("pv", targets=["ret"], terms=terms, session="day", session_gap="reset", half_life=float("inf"))
out = pl.scan_parquet("noisy.parquet").rheon.fit_predict([spec]).collect()

# 2. Each day's terms on its last row, over the day's true variance.
last = out.select("day", pl.col("pv").struct.unnest()).group_by("day", maintain_order=True).last()
ratio = {term: last[f"{term}_ret"] / pl.Series(day_var * (m - 1) / m) for term in terms}
for term, r in ratio.items():
    print(f"{term}: mean over the truth {r.mean():.2f}, its spread across days {r.std():.2f}")
```

```text
rv: mean over the truth 1.30, its spread across days 0.15
rk: mean over the truth 1.00, its spread across days 0.31
```

The sum of squares reads 30% high on every day, the noise's `2·390·0.02²
= 0.31` added to a mean variance near 1.25. The kernel is right on
average, and its spread across days is twice as large: it trades the
noise's bias for variance.

## Check the result

**Hold `bns_<t>` to its rate on days known to be calm.** On days without a
jump it is a standard normal, so it passes 2.33 on about 1% of them.

| what you see | what it means | what to do |
|---|---|---|
| `rv_<t>` and `bv_<t>` apart on most days | jumps, or noise in the prices, which the two measures read differently | compare `rv_<t>` with a realized kernel from `power_variation`; where the kernel is lower too, the gap is noise |
| `rv_<t>` grows when the returns are sampled more often | noise in the prices | sample less often, or read a realized kernel |
| a day's measure that includes the day before | no `session` was given, or `session_gap` is not `"reset"` | give both, or a window of the day's length |

Every parameter is in the docstrings of
[`realized`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.realized)
and
[`power_variation`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.power_variation),
and each field in [OUTPUTS.md](../OUTPUTS.md#realized). [Forecast a
return's variance](forecast-a-returns-variance.md) forecasts the next
day's variance from daily returns.
