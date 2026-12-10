<!-- kind: how-to -->
# Fit a distribution to a target

This how-to is for anyone who needs more of a series than its mean: a band
to hold a reading to, a value at risk and the expected shortfall past it,
or a score of how surprising each row was. It fits `dist_fit` to a column
and chooses the family by the tails the column has. It reads each row's
quantiles and shortfalls from the rows before it, and checks the fit by
how often the rows fall past their own quantile.

## Prerequisites

These steps need the library and a column to fit:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- A numeric column, one row a period in [clock](../GLOSSARY.md#time)
  order. For one fit per series, give the spec a `group` column, as [Fit
  one model per group](fit-one-model-per-group.md) shows.
- The parameters of
  [`rp.spec.dist_fit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dist_fit),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#dist_fit--what-values-will-the-target-take)
  gives each family's density and how its fit starts.

## Fit a distribution and read its tail

`dist_fit` fits each target on its own, by weighted maximum likelihood,
the older rows weighing less by the decay. Every value a row reports is
read from the fit before the row is learned, so each is a forecast of
that row.

1. **Name the column in `targets`.**
2. **Choose the family by the support and tails.** Keep the default
   `"normal"` where the tails are a normal's. Give `"t"`, Student's t, where
   they are heavier, as a return's are: its learned degrees of freedom,
   `df_<t>`, say how heavy, the lower the heavier. Give `"skewt"`,
   `"johnsonsu"` or `"nig"` where one tail is longer than the other, and
   `"ged"` where the tails may be lighter than a normal's. For positive
   series such as durations, volumes or spreads, give `"lognormal"`,
   `"gamma"` or `"weibull"`, whose lower bound is `floc` (`0.0` by default).
3. **List the levels in `quantiles` and `es_levels`.** `quantiles=[0.01]`
   writes `q0.01_<t>`, the 1% quantile, and `es_levels=[0.01]` writes
   `es0.01_<t>`, the mean of the values below it, the expected shortfall.
4. **Set `floc` when the location or lower bound is known.** Give `floc=0.0`
   for a return series whose mean is taken to be 0. On `"lognormal"`,
   `"gamma"` and `"weibull"`, `floc` defaults to `0.0` and fixes the lower
   bound of the support; positive-weight rows at or below `floc` are refused
   unless `resolution` is set (which allows `y == floc`).
5. **Give `resolution` for quantized or tick-grid targets.** Setting
   `resolution=tick` fits the interval likelihood `F(y + tick/2) − F(y − tick/2)`
   instead of a continuous density, reports mid-PIT in `pit_<t>` and
   interval log-probability in `log_score_<t>` (not comparable with
   continuous density `log_score_<t>`), and keeps `quantiles` and
   `es_levels` on the latent continuous scale.
6. **Give `half_life`** in rows, or in the clock's units, so the fit
   follows a series whose spread changes.
7. **Run the query, and read the fields for each target.** Under iterative
   likelihood configurations (`"t"`, `"skewt"`, `"ged"`, `"johnsonsu"`,
   `"nig"`, `"weibull"`, or any family with `resolution`), a row is withheld
   as `not_converged` until the fit's start, about 30 to 50 rows of equal
   weight. On tail/skew families, the shape is withheld as
   `shape_unidentified` while the tails cannot be told from a normal's.

This code draws 20,000 returns from Student's t with 4 degrees of freedom,
whose scale doubles halfway, and fits a normal and a t to them:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 20,000 returns of Student's t at 4 degrees of freedom, scaled by 0.01, then by 0.02 from row 10,000.
rng = np.random.default_rng(11)
n = 20_000
scale = np.where(np.arange(n) < 10_000, 0.01, 0.02)
pl.DataFrame({"ret": scale * rng.standard_t(4, n)}).write_parquet("returns.parquet")

# 1 to 5. A normal and a t, each with its 1% quantile and the mean below it, at a half-life of 1,000 rows.
levels = dict(quantiles=[0.01], es_levels=[0.01], floc=0.0, half_life=1_000.0)
specs = [
    rp.spec.dist_fit("normal", targets=["ret"], **levels),
    rp.spec.dist_fit("t", targets=["ret"], family="t", **levels),
]
out = pl.scan_parquet("returns.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# 6. Why the t withheld its first rows, and each fit's reading at the last row.
reason = out["t"].struct.field("withheld_reason_ret")
print(out.with_columns(reason=reason, after_change=pl.col("row") >= 10_000)
      .group_by("after_change", "reason").len().sort("after_change", "len"))
for name in ("normal", "t"):
    last = out[name].struct.unnest().row(-1, named=True)
    df = f"df {last['df_ret']:.2f}, " if name == "t" else ""
    print(f"{name}: {df}1% quantile {last['q0.01_ret']:.4f}, mean below it {last['es0.01_ret']:.4f}")
```

```text
shape: (6, 3)
┌──────────────┬────────────────────┬──────┐
│ after_change ┆ reason             ┆ len  │
│ ---          ┆ ---                ┆ ---  │
│ bool         ┆ cat                ┆ u32  │
╞══════════════╪════════════════════╪══════╡
│ false        ┆ no_weight          ┆ 1    │
│ false        ┆ shape_unidentified ┆ 2    │
│ false        ┆ not_converged      ┆ 39   │
│ false        ┆ null               ┆ 9958 │
│ true         ┆ not_converged      ┆ 3526 │
│ true         ┆ null               ┆ 6474 │
└──────────────┴────────────────────┴──────┘
normal: 1% quantile -0.0680, mean below it -0.0779
t: df 3.61, 1% quantile -0.0776, mean below it -0.1115
```

At the last row the true 1% quantile is 0.02 times the t's −3.75, so
−0.0749, and the mean below it −0.1044. The t reads both within 7% and
finds a tail near the 4 degrees of freedom drawn. The normal's tail is
too light, so its quantile is too near 0 and its shortfall a quarter
short.

The t's start took 39 rows. When the scale doubled at row 10,000, the
fit moved far from where its rows had held it. It withheld its readings
as `not_converged` for 3,526 rows, about three and a half half-lives,
until the rows since the change held it again. The normal
reported on every row.

## Check the result

**Count the rows that fall below their own 1% quantile.** Each row's
quantile was forecast before the row, so where the fit's tail is right
about 1% of rows fall below it. `pit_<t>` is the fit's distribution
function at the row's own value, so a row below its quantile has a `pit`
under 0.01. The mean `log_score_<t>` says which family fits the rows
better, the higher the better:

```python
late = out.filter(pl.col("t").struct.field("pit_ret").is_not_null())   # the rows both fits report
for name in ("normal", "t"):
    fit = late[name].struct.unnest()
    print(f"{name}: share below its 1% quantile {(fit['pit_ret'] < 0.01).mean():.4f}, "
          f"mean log score {fit['log_score_ret'].mean():.3f}")
```

```text
normal: share below its 1% quantile 0.0186, mean log score 2.561
t: share below its 1% quantile 0.0121, mean log score 2.645
```

On the rows both fits reported, the t's quantile was passed on 1.2% of
rows and the normal's on 1.9%, almost twice its level. The t's higher
mean log score says the same of the whole distribution.

| what you see | what it means | what to do |
|---|---|---|
| more rows below the 1% quantile than 1% | the family's tail is too light for the series | give `family="t"`, or a skewed family where one tail is the longer |
| `withheld_reason_<t>` `shape_unidentified` on most rows | the rows' tails cannot be told from a normal's | read `family="normal"`, which then fits as well |
| `not_converged` on a run of rows after a change in the series | the fit is moving to the new spread, and reports again once the rows since the change hold it | read the normal's fit beside it over the run, or shorten `half_life` |
| `not_converged` scattered over every stretch | a `half_life` so short that sampling noise moves the fit | lengthen `half_life`; at about 20 rows the t withheld about a tenth of its rows, at 200 almost none |
| `es<level>_<t>` null with `withheld_reason_<t>` `infinite` | under the t at `df_<t>` 1 the tail has no mean | read the quantile, or fit a lighter-tailed family |
| `degenerate_variance` | every value learned was the same, or equal to `floc` | check the column, or leave `floc` out |
| error saying a value is outside a positive family's support | a positive-weight row has `y <= floc` (or `y < floc` with `resolution`) | set `floc` below the data, give the row weight 0 to score without learning, or set `resolution` if values rounded to `floc` |

Every parameter is in `dist_fit`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dist_fit),
and each field in [OUTPUTS.md](../OUTPUTS.md#dist_fit). For the
quantiles of a column with no family assumed, see [Track a column's
quantiles](track-a-columns-quantiles.md).
