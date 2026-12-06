<!-- kind: how-to -->
# Shrink each group's fit toward a parent

This how-to is for anyone who fits one model per group, such as one per
store or per ticker, where many groups have too few rows for a fit of
their own. It fits a parent `ewridge` over every group, and a child
`ewridge` per group that shrinks its coefficients toward the parent's
with `prior_from` and `prior_weight`. A group with few rows then borrows
the parent's fit, and one with many rows keeps its own.

## Prerequisites

These steps need the library and a grouped stream:

- rheon installed with Polars, and numpy for the recipe, which builds
  its own data and saves it to a parquet file.
- A group column, and the target and features, in
  [clock](../GLOSSARY.md#time) order.
- [Fit one model per group](fit-one-model-per-group.md), which shows
  how `group` gives each group a model of its own.
- The parameters of
  [`rheon.spec.ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#ewridge--exponentially-weighted-ridge-regression)
  gives the prior's update equations.

## Shrink each group toward the whole

The child's prior adds `prior_weight * (β - β_parent)` to its normal
equations, so its coefficients are pulled toward the parent's. Under the
default `standardize=False`, `prior_weight` counts rows of a feature of
variance 1: a group's own slope takes over from the parent's once it has
about that many rows.

1. **Fit the parent: an `ewridge` with no `group`,** over every row.
2. **Fit the child: an `ewridge` with the same `targets`, `features` and
   `fit_intercept`, and a `group`.** The bank runs the parent first on
   each row, and the child reads the parent's coefficients as they stand
   after the row.
3. **Give the child `prior_from` the parent's name, and `prior_weight`
   a number of rows,** such as 3, 10 or 30.
4. **Give `prior_include_intercept=False` where the groups' levels
   differ,** so that only the slopes are pulled, and each group keeps its
   own level.
5. **Run one child per choice, beside the parent alone and the groups
   alone, and compare their errors on the same rows.**

This code draws 3,000 rows of sales from 60 stores, about 50 rows each.
Each store has a level of its own, spread by 1 about 5, and a slope on
`x` near the others', spread by 0.2 about 1:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 60 stores, each with its own level and a slope near 1, and noise of variance 1.
rng = np.random.default_rng(26)
stores, n = 60, 3_000
store = rng.integers(0, stores, n)
level = 5.0 + rng.standard_normal(stores)
slope = 1.0 + 0.2 * rng.standard_normal(stores)
x = rng.standard_normal(n)
sales = level[store] + slope[store] * x + rng.standard_normal(n)
pl.DataFrame({"store": [f"s{s:02d}" for s in store], "x": x, "sales": sales}).write_parquet("stores.parquet")

# 1 and 2. The parent over every store, and each store alone.
inf = float("inf")
common = dict(targets=["sales"], features=["x"], half_life=inf)
specs = [
    rp.spec.ewridge("parent", **common),
    rp.spec.ewridge("alone", **common, group="store"),
]
# 3 and 4. Children at three prior weights, pulling the level and the slope, or the slope alone.
for weight in (3.0, 10.0, 30.0):
    for level_too in (True, False):
        name = f"{weight:g} rows, {'level and slope' if level_too else 'slope only'}"
        specs.append(rp.spec.ewridge(name, **common, group="store", prior_from="parent",
                                     prior_weight=weight, prior_include_intercept=level_too))
out = pl.scan_parquet("stores.parquet").rheon.fit_predict(specs).collect()

# 5. Each spec's mean squared error on the rows every spec predicts, and on each store's first 15 rows.
out = out.with_columns(nth=pl.int_range(pl.len()).over("store"))
rows = out.filter(pl.all_horizontal(pl.col(s["name"]).struct.field("resid_sales").is_not_null() for s in specs))
for spec in specs:
    resid = pl.col(spec["name"]).struct.field("resid_sales")
    every, first = rows.select((resid ** 2).mean().alias("every"), (resid ** 2).filter(pl.col("nth") < 15).mean().alias("first")).row(0)
    print(f"{spec['name']}: {every:.2f} on every row, {first:.2f} on the first 15")
```

```text
parent: 2.13 on every row, 2.18 on the first 15
alone: 1.71 on every row, 3.58 on the first 15
3 rows, level and slope: 1.10 on every row, 1.32 on the first 15
3 rows, slope only: 1.08 on every row, 1.26 on the first 15
10 rows, level and slope: 1.19 on every row, 1.52 on the first 15
10 rows, slope only: 1.07 on every row, 1.23 on the first 15
30 rows, level and slope: 1.41 on every row, 1.80 on the first 15
30 rows, slope only: 1.06 on every row, 1.22 on the first 15
```

The noise's variance is 1, so a fit that errs 1.06 is nearly exact. The
parent misses each store's level, and the stores alone err more than
three times the noise on their first rows, where two coefficients rest on
a few rows. The children err least, on every row and on the first. Here
the levels differ by more than the slopes, so pulling the slope alone
does best, and the more so the larger the weight. A child predicts from a
store's first row, reading the parent's coefficients there, where a store
alone waits for rows enough to fit its own.

## Check the result

**Compare the children's errors with the parent's and the groups'
alone, on the same rows.** A child should err less than both: less than
the parent, since it keeps each group's own fit, and less than the groups
alone on each group's first rows, since it borrows the parent's there.
**Search `prior_weight` over a few values, as the recipe does,** and
keep the one that errs least.

| what you see | what it means | what to do |
|---|---|---|
| the child errs no less than the groups alone | the groups have many rows each, so they need no prior | leave the prior out, or give a smaller `prior_weight` |
| the child errs no less than the parent | the groups do not differ, or `prior_weight` is so large that every group reads the parent's fit | use the parent alone, or give a smaller `prior_weight` |
| pulling the level errs more than pulling the slope alone | the groups' levels differ more than their slopes | give `prior_include_intercept=False` |
| an error that the parent and child must share `targets` or `features` | the prior is coefficient by coefficient, so the two must fit the same ones in the same order | give the child the parent's `targets`, `features` and `fit_intercept` |
| an error that `prior_from` needs `prior_weight` | the prior has no strength without it | give `prior_weight`, a number of rows |
| a feature in small units, such as returns, takes the parent's slope for thousands of rows | under `standardize=False` the weight counts rows of a feature of variance 1 | give `standardize=True`, under which `prior_weight` counts rows in any units |

Every parameter is in `ewridge`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge).
[Hierarchical shrinkage toward a parent
spec](../MODELS.md#ewridge--exponentially-weighted-ridge-regression) in
its entry in MODELS.md gives the prior's equations, the order in which
the bank runs parent and child, and the rules for an `embargo`.
