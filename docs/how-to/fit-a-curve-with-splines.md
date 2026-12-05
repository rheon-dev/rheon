<!-- kind: how-to -->
# Fit a curve with splines

This how-to is for anyone whose target bends with a feature, such as a
power load that rises in both cold and heat. It keeps a linear model, for
its speed and its coefficients. It expands the feature
into spline columns in the query with `rp.ops.natural_spline` or
`rp.ops.bspline`, lets the slope change at a known threshold with
`rp.ops.hinge`, and adds products of features with `rp.ops.interactions`.

## Prerequisites

These steps need the library and a feature whose effect is not a straight
line:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- A linear model to fit the columns, such as
  [`ewridge`](../MODELS.md#ewridge--exponentially-weighted-ridge-regression),
  `rls` or `sgd`. Any spec that takes `features` reads them.
- The functions' docstrings:
  [`rp.ops.natural_spline`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.natural_spline),
  [`rp.ops.bspline`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.bspline),
  [`rp.ops.hinge`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.hinge)
  and
  [`rp.ops.interactions`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.interactions).

Each function returns a list of Polars expressions, one a new column. A
column depends on its own row's value alone, so it keeps no state, and the
output is the same under any chunking.

## Fit a smooth curve in one feature

A spline basis turns one feature into several columns. A linear fit on
those columns is a smooth curve in the feature, its shape learned from the
rows like any other coefficients.

1. **Choose the knots.** Give the lowest and highest values the feature
   takes, and a few points between, such as its quantiles. More knots let
   the curve bend more often, and each adds a coefficient to learn.
2. **Build the columns with `rp.ops.natural_spline(feature, knots)`.** It
   gives one column fewer than the knots, cubic between the knots and a
   straight line beyond them. `rp.ops.bspline` gives a B-spline basis of
   any `degree`, held flat beyond the knots by default.
3. **Add the columns in the query with `with_columns`, and name them in
   `features`.** Read the names from the expressions with
   `e.meta.output_name()`, or give `prefix=`. The default leaves out the
   one column that would duplicate the model's intercept.

This code draws a power load that falls with temperature to a minimum at
18 degrees and rises after, and fits it on the temperature alone and on a
natural spline of it:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 20,000 hours of a load 50 + 0.08 (temp - 18)^2, with noise of standard deviation 3.
rng = np.random.default_rng(5)
n = 20_000
temp = rng.uniform(-10.0, 35.0, n)
load = 50 + 0.08 * (temp - 18) ** 2 + rng.normal(0, 3, n)
pl.DataFrame({"temp": temp, "load": load}).write_parquet("load.parquet")

# 1 and 2. Knots at the ends of the range and every 10 degrees between.
knots = [-10.0, 0.0, 10.0, 20.0, 30.0, 35.0]
basis = rp.ops.natural_spline("temp", knots)
names = [e.meta.output_name() for e in basis]
print(names)

# 3. A straight line in temp, and a line in the spline columns.
specs = [
    rp.spec.ewridge("straight", targets=["load"], features=["temp"], half_life=5000),
    rp.spec.ewridge("spline", targets=["load"], features=names, half_life=5000),
]
out = pl.scan_parquet("load.parquet").with_columns(basis).rheon.fit_predict(specs).collect().with_row_index("row")

# The root mean squared residual of each, after its first 1,000 rows.
late = out.filter(pl.col("row") >= 1_000)
for s in ("straight", "spline"):
    print(f"{s}: {(late[s].struct.field('resid_load') ** 2).mean() ** 0.5:.3f}")
```

```text
['temp_ns_0', 'temp_ns_1', 'temp_ns_2', 'temp_ns_3', 'temp_ns_4']
straight: 12.416
spline: 2.983
```

The straight line misses by 12. The spline's residual is the noise's
standard deviation of 3, so it has found the curve.

## Change the slope at a known threshold

Where the slope changes at a value you know, such as heating that starts
below 15 degrees, one hinge column fits it with one coefficient, and that
coefficient reads as the change in slope.

1. **Build the column with `rp.ops.hinge(x, [k])`.** It is
   `max(0, x - k)`, zero below the knot and rising after it. For a change
   below a threshold, give `15.0 - pl.col("temp")` as `x` and 0 as the knot.
2. **Keep the feature itself in `features`.** The hinge gives only the
   change, and the feature gives the slope on the other side.

This code plants a slope of 0.5 a degree and 2.0 more a degree below 15,
and reads both back:

```python
# A load with a slope of 0.5 a degree, and 2.0 more a degree below 15.
rng = np.random.default_rng(6)
load2 = 40 + 0.5 * temp + 2.0 * np.maximum(0.0, 15.0 - temp) + rng.normal(0, 2, n)
pl.DataFrame({"temp": temp, "load": load2}).write_parquet("heating.parquet")

# 1. max(0, 15 - temp), named below_15_0.
hinge = rp.ops.hinge(15.0 - pl.col("temp"), [0.0], prefix="below_15")

# 2. The temperature and the hinge, every row weighed alike.
bank = rp.ModelBank([rp.spec.ewridge("kinked", targets=["load"], features=["temp", "below_15_0"], half_life=float("inf"))])
bank.fit(pl.scan_parquet("heating.parquet").with_columns(hinge))
print(bank.coef().select("term", "coef"))
```

```text
shape: (3, 2)
┌────────────┬───────────┐
│ term       ┆ coef      │
│ ---        ┆ ---       │
│ str        ┆ f64       │
╞════════════╪═══════════╡
│ intercept  ┆ 40.008339 │
│ temp       ┆ 0.49926   │
│ below_15_0 ┆ 1.999627  │
└────────────┴───────────┘
```

## Let one feature change another's effect

Where a feature's effect depends on another, such as a price that matters
more during a promotion, their product is the column that carries it.

1. **Build the products with `rp.ops.interactions([a, b, ...])`.** It gives
   every product of two columns, named `a_x_b`, and of up to `degree`
   columns. `include_self=True` adds each column's square.
2. **Name the columns and their products in `features`.**

This code plants a price slope of −8, and −6 more during a promotion:

```python
# Units sold: -8 a unit of price, 20 more during a promotion, and -6 more a unit of price during it.
rng = np.random.default_rng(7)
price = rng.uniform(1, 5, n)
promo = (rng.random(n) < 0.3).astype(float)
units = 100 - 8 * price + 20 * promo - 6 * price * promo + rng.normal(0, 4, n)
pl.DataFrame({"price": price, "promo": promo, "units": units}).write_parquet("sales.parquet")

# 1 and 2. price, promo and their product price_x_promo.
products = rp.ops.interactions(["price", "promo"])
bank = rp.ModelBank([rp.spec.ewridge("demand", targets=["units"], features=["price", "promo", "price_x_promo"], half_life=float("inf"))])
bank.fit(pl.scan_parquet("sales.parquet").with_columns(products))
print(bank.coef().select("term", "coef"))
```

```text
shape: (4, 2)
┌───────────────┬───────────┐
│ term          ┆ coef      │
│ ---           ┆ ---       │
│ str           ┆ f64       │
╞═══════════════╪═══════════╡
│ intercept     ┆ 99.955313 │
│ price         ┆ -7.980199 │
│ promo         ┆ 19.982313 │
│ price_x_promo ┆ -5.998295 │
└───────────────┴───────────┘
```

## Check the result

**Compare the residuals with and without the new columns**, as the first
section does. Where the columns help, the residual falls toward the
noise.

**Check what the curve does past the last knot.** A row beyond the knots
reads the basis's tail: a natural spline continues in a straight line, and
a B-spline under its default `extrapolation="constant"` holds its value at
the knot. This code fits both on the load and reads them at 40 and 45
degrees, past the last knot at 35:

```python
# A B-spline basis on the same knots, fitted beside the natural spline.
bs = rp.ops.bspline("temp", knots)
spec_bs = rp.spec.ewridge("bspline", targets=["load"], features=[e.meta.output_name() for e in bs], half_life=5000)
bank = rp.ModelBank([specs[1], spec_bs])
bank.fit(pl.scan_parquet("load.parquet").with_columns(basis + bs))

# Two temperatures past the last knot, with no target.
probe = pl.DataFrame({"temp": [40.0, 45.0]}).with_columns(basis + bs, load=pl.lit(None, pl.Float64))
pred = bank.predict(probe)
print(pred.select("temp", natural=pl.col("spline").struct.field("pred_load"), bspline=pl.col("bspline").struct.field("pred_load"), truth=50 + 0.08 * (pl.col("temp") - 18) ** 2))
```

```text
shape: (2, 4)
┌──────┬───────────┬───────────┬────────┐
│ temp ┆ natural   ┆ bspline   ┆ truth  │
│ ---  ┆ ---       ┆ ---       ┆ ---    │
│ f64  ┆ f64       ┆ f64       ┆ f64    │
╞══════╪═══════════╪═══════════╪════════╡
│ 40.0 ┆ 84.758748 ┆ 73.168869 ┆ 88.72  │
│ 45.0 ┆ 96.638768 ┆ 73.168869 ┆ 108.32 │
└──────┴───────────┴───────────┴────────┘
```

Neither knows the curve past the rows it has learned. The natural spline
follows the last slope, and the B-spline stays flat.

| what you see | what it means | what to do |
|---|---|---|
| a residual no smaller than the straight line's | the knots miss the bend, or the effect is a straight line | put knots where the feature's rows are, such as its quantiles |
| coefficients that swing from row to row | too many knots for the rows, so neighboring columns trade off | use fewer knots, or give `ridge` |
| predictions that run wild past the range learned | a B-spline under `extrapolation="linear"`, or a high `degree` | use `natural_spline`, or keep `bspline`'s default `"constant"` |
| null predictions on rows beyond the knots | `bspline` under `extrapolation="null"` | widen the knots to the feature's range |
| a hinge coefficient that reads as the whole slope | the feature itself is not in `features` | name the feature beside its hinge |

Each function's options, among them `include_bias` and `degree`, are in its
docstring under
[`rp.ops`](https://rheon-dev.github.io/rheon/ops.html).
