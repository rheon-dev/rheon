<!-- kind: how-to -->
# Fit a curve with splines

Capture bends, kinks, and feature interactions while keeping the speed and interpretable coefficients of a linear model. Expand features directly in your Polars query using `rp.ops.natural_spline` or `rp.ops.bspline` for smooth curves, `rp.ops.hinge` for slope changes at known thresholds, and `rp.ops.interactions` for feature products.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for generating synthetic data and saving it to Parquet.
- A linear model to fit the expanded columns, such as [`ewridge`](../models/regression.md#ewridge--exponentially-weighted-ridge-regression), `rls`, or `sgd` (any spec taking `features` accepts them).
- API reference for [`rp.ops.natural_spline`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.natural_spline), [`rp.ops.bspline`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.bspline), [`rp.ops.hinge`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.hinge), and [`rp.ops.interactions`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.interactions).

Each helper returns a list of stateless Polars expressions—one per basis column. Because each output depends solely on the current row's inputs, results are identical under any chunking.

## Fit a smooth curve in one feature

A spline basis expands one feature into several smooth basis columns so a linear fit traces a nonlinear curve with standard online coefficients.

1. **Choose the knots.** Span the feature's minimum and maximum with interior knots placed where the data live (such as quantiles). More knots allow sharper bends while adding one coefficient per knot.
2. **Build the basis with `rp.ops.natural_spline(feature, knots)`.** It produces one fewer column than knots, fitting cubic segments between knots and linear tails outside them. Alternatively, `rp.ops.bspline` creates a B-spline basis of any `degree` that holds flat beyond the outer knots by default.
3. **Add the basis in `with_columns` and pass its column names to `features`.** Extract generated names via `e.meta.output_name()`, or set `prefix=`. By default, the basis omits the constant column that would duplicate the model's intercept.

This example simulates power load as a U-shaped curve in temperature (`50 + 0.08 × (temp − 18)²` plus noise of standard deviation 3) and compares a linear term against a natural spline basis:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 20,000 hours of U-shaped load around 18 degrees with noise sd=3.
rng = np.random.default_rng(5)
n = 20_000
temp = rng.uniform(-10.0, 35.0, n)
load = 50 + 0.08 * (temp - 18) ** 2 + rng.normal(0, 3, n)
pl.DataFrame({"temp": temp, "load": load}).write_parquet("load.parquet")

# 1 & 2. Build a natural spline basis with knots spanning [-10, 35] every 10 degrees.
knots = [-10.0, 0.0, 10.0, 20.0, 30.0, 35.0]
basis = rp.ops.natural_spline("temp", knots)
names = [e.meta.output_name() for e in basis]
print(names)

# 3. Fit a plain linear model alongside a ridge model on the spline basis.
specs = [
    rp.spec.ewridge("straight", targets=["load"], features=["temp"], half_life=5000),
    rp.spec.ewridge("spline", targets=["load"], features=names, half_life=5000),
]
out = pl.scan_parquet("load.parquet").with_columns(basis).rheon.fit_predict(specs).collect().with_row_index("row")

# Compare out-of-sample RMSE after the first 1,000 rows.
late = out.filter(pl.col("row") >= 1_000)
for s in ("straight", "spline"):
    print(f"{s}: {(late[s].struct.field('resid_load') ** 2).mean() ** 0.5:.3f}")
```

```text
['temp_ns_0', 'temp_ns_1', 'temp_ns_2', 'temp_ns_3', 'temp_ns_4']
straight: 12.416
spline: 2.983
```

The linear model misses by more than 12 (`12.416`), whereas the spline basis reaches the `3.0` irreducible noise floor (`2.983`).

## Change the slope at a known threshold

When a slope changes sharply at a known threshold—such as heating load turning on below 15 degrees—a single hinge column captures the kink with one directly interpretable coefficient.

1. **Create the hinge column with `rp.ops.hinge(x, [k])`**, which computes `max(0, x - k)`. For a kink below a threshold such as 15 degrees, pass `15.0 - pl.col("temp")` with knot `0`.
2. **Keep the raw feature in `features` beside the hinge.** The raw feature estimates the baseline slope, and the hinge coefficient estimates the slope change past the threshold.

This example plants a base slope of `0.5` per degree plus an extra `2.0` per degree below 15 degrees and recovers both slopes:

```python
# Simulate load with slope 0.5 per degree plus an extra 2.0 per degree below 15.
rng = np.random.default_rng(6)
load2 = 40 + 0.5 * temp + 2.0 * np.maximum(0.0, 15.0 - temp) + rng.normal(0, 2, n)
pl.DataFrame({"temp": temp, "load": load2}).write_parquet("heating.parquet")

# 1. Build max(0, 15 - temp), named below_15_0.
hinge = rp.ops.hinge(15.0 - pl.col("temp"), [0.0], prefix="below_15")

# 2. Fit temp and the hinge column together without decay.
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

When one feature alters the slope of another—such as price elasticity increasing during a promotion—add their interaction column to capture the joint effect.

1. **Generate product columns with `rp.ops.interactions([a, b, ...])`.** It produces pairwise products named `a_x_b` (or higher products up to `degree`). Pass `include_self=True` to add squared terms.
2. **Pass both the base columns and the interaction columns to `features`.**

This example plants a price slope of `−8` plus an extra `−6` during promotions and recovers every term:

```python
# Simulate unit sales: -8 per unit price, +20 during a promo, and -6 extra price slope during a promo.
rng = np.random.default_rng(7)
price = rng.uniform(1, 5, n)
promo = (rng.random(n) < 0.3).astype(float)
units = 100 - 8 * price + 20 * promo - 6 * price * promo + rng.normal(0, 4, n)
pl.DataFrame({"price": price, "promo": promo, "units": units}).write_parquet("sales.parquet")

# 1 & 2. Expand price * promo and fit alongside the main effects.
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

## Key parameters

Control knot placement, basis degree, boundary extrapolation, and generated column names with these core basis-helper parameters:

| parameter | default | effect |
|---|---|---|
| `knots` | required | Ordered breakpoints spanning the feature range for `natural_spline`, `bspline`, or `hinge`. |
| `degree` | `3` (`bspline`), `2` (`interactions`) | Polynomial degree for B-spline segments or maximum interaction order for feature products. |
| `extrapolation` (on `bspline`) | `"constant"` | Boundary rule beyond outer knots: `"constant"` holds flat, `"linear"` extends linearly, `"null"` writes null. |
| `include_bias` | `False` | Omits the constant basis column by default so it does not duplicate the model's intercept. |
| `prefix` | `None` | Custom name prefix for generated basis columns instead of deriving names from the input expression. |
| `include_self` (on `interactions`) | `False` | Set `True` to include squared and self-power columns alongside cross-feature products. |

## Check the result

**Compare out-of-sample residuals with and without the expanded columns**, as in [Fit a smooth curve in one feature](#fit-a-smooth-curve-in-one-feature). Useful basis columns pull residuals toward the noise floor.

**Verify extrapolation behavior beyond the outer knots.** Rows past the last knot follow the basis's boundary rule: a natural spline extends linearly along its boundary slope, whereas a B-spline under its default `extrapolation="constant"` holds the knot value flat. This example compares both at 40 and 45 degrees (past the final knot at 35):

```python
# Fit a B-spline basis on the same knots alongside the natural spline.
bs = rp.ops.bspline("temp", knots)
spec_bs = rp.spec.ewridge("bspline", targets=["load"], features=[e.meta.output_name() for e in bs], half_life=5000)
bank = rp.ModelBank([specs[1], spec_bs])
bank.fit(pl.scan_parquet("load.parquet").with_columns(basis + bs))

# Probe both models at 40 and 45 degrees beyond the outer knot at 35.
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

Neither basis knows the quadratic curvature past 35 degrees: the natural spline continues linearly while the B-spline stays flat at `73.17`.

| what you see | what it means | what to do |
|---|---|---|
| residual no smaller than a linear fit | knots miss the bend, or the relationship is linear | place knots where data concentrate, such as feature quantiles |
| coefficients swing wildly across rows | too many knots for the sample weight, creating collinear basis columns | use fewer knots or increase `ridge` |
| predictions blow up past the fitted range | B-spline with `extrapolation="linear"` or high `degree` | switch to `natural_spline` or keep `bspline`'s default `"constant"` |
| null predictions past outer knots | `bspline` configured with `extrapolation="null"` | widen knots to cover the full feature range |
| hinge coefficient equals the full slope | base feature omitted from `features` | include the raw feature alongside its hinge column |

When you do not know which curves or multi-feature interactions exist upfront, switch to `krls` in [Fit a nonlinear relation with kernel ridge](fit-a-nonlinear-relation-with-kernel-ridge.md) or `hoeffding_tree_regressor` in [Grow a decision tree on the stream](grow-a-decision-tree-on-the-stream.md).

## Next steps

Extend this workflow with related guides and references:

- [Fit a nonlinear relation with kernel ridge](fit-a-nonlinear-relation-with-kernel-ridge.md) — learn smooth nonlinearities automatically without choosing knots.
- [Fit locally along a feature](fit-locally-along-a-feature.md) — estimate a one-sided local linear curve by sorting on a feature.
- [Make seasonal features](make-seasonal-features.md) — add Fourier and calendar basis columns for periodic patterns.
- [`rp.ops` API reference](https://rheon-dev.github.io/rheon/ops.html) — full options for `natural_spline`, `bspline`, `hinge`, and `interactions`.
