<!-- kind: how-to -->
# Predict an expectile

This how-to is for anyone who sets a level on the high side of a target,
such as a loss, a latency or a demand to stock for. The level should
weigh how far the high rows go, as well as how many there are. It fits
`expectile`, an asymmetric mean of the target given its features,
compares it with `quantile`, and checks the fit by the balance that
defines it.

## Prerequisites

These steps need the library and a target with features:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- A target and its feature columns in [clock](../GLOSSARY.md#time) order.
- The parameters of
  [`rp.spec.expectile`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.expectile),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#expectile--expectile-regression) gives the
  update.

## Fit the expectile

The `tau` expectile minimises the squared error with the rows above the
fit weighed `tau` and those at or below it `1 − tau`. At 0.5 it is the
least-squares mean. At 0.9 a row above the fit counts nine times one
below it, so the fit sits high, and a row far above it pulls it up by its
distance. A `quantile` fit at 0.9 has a tenth of the rows above it,
however far they lie.

1. **Name the target in `targets` and the columns it depends on in
   `features`.**
2. **Give the level in `expectile`,** such as `0.9`. Each level is its own
   spec: two levels share no sums, so two specs cost what one of two
   levels would.
3. **Give `half_life`** for a fit that follows a drifting relation, or
   `float("inf")` to weigh every row the same. `window_rows` or
   `window_size` fits the last rows alone, refit exactly on every row.
4. **Run it, and read the fit.** A query writes `pred_<t>`, the
   expectile at the row's features from the rows before it, and
   `ModelBank.coef()` gives the coefficients.

This code builds a demand with skewed noise and rare spikes, once with
spikes of 20 and once of 100, and fits the 0.9 expectile and the 0.9
quantile to each:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Demand 10 + 2x with exponential noise, and a spike on one row in 200: of 20, then of 100.
rng = np.random.default_rng(13)
n = 40_000
x = rng.standard_normal(n)
base = 10.0 + 2.0 * x + rng.exponential(1.0, n)
spike = rng.random(n) < 0.005
for size in (20.0, 100.0):
    pl.DataFrame({"x": x, "demand": base + spike * size}).write_parquet(f"demand_{size:.0f}.parquet")

# 1 to 3. The 0.9 expectile and the 0.9 quantile, every row counting the same.
common = dict(targets=["demand"], features=["x"], half_life=float("inf"))
specs = [rp.spec.expectile("e90", expectile=0.9, **common), rp.spec.quantile("q90", quantile=0.9, **common)]

# 4. Each fit's coefficients under each size of spike.
for size in (20, 100):
    bank = rp.ModelBank(specs)
    bank.fit(pl.scan_parquet(f"demand_{size}.parquet"))
    coef = {(r["spec"], r["term"]): r["coef"] for r in bank.coef().iter_rows(named=True)}
    print(f"spikes of {size}: expectile {coef[('e90', 'intercept')]:.2f} + {coef[('e90', 'x')]:.2f}x, "
          f"quantile {coef[('q90', 'intercept')]:.2f} + {coef[('q90', 'x')]:.2f}x")
```

```text
spikes of 20: expectile 12.53 + 1.97x, quantile 12.39 + 1.99x
spikes of 100: expectile 15.62 + 1.92x, quantile 12.39 + 1.99x
```

Both fits find the slope of 2. With spikes of 20 they stand near each
other. With spikes of 100 on the same rows, the expectile rises by 3.1
and the quantile does not move. The same share of rows lies above it,
and how far they lie does not count.

## Check the result

**Hold the fit to its own balance.** The `tau` expectile is where `tau`
times the mean shortfall above it equals `1 − tau` times the mean excess
below it. On rows the fit forecast before learning them, the ratio of the
two should be near 1:

```python
out = pl.scan_parquet("demand_100.parquet").rheon.fit_predict([specs[0]]).collect().slice(2_000)
resid = out["e90"].struct.field("resid_demand").to_numpy()
above, below = resid[resid > 0].sum(), -resid[resid <= 0].sum()
print(f"0.9 x above / (0.1 x below): {0.9 * above / (0.1 * below):.3f}")
```

```text
0.9 x above / (0.1 x below): 1.033
```

The ratio is within 4% of 1, on rows each forecast before it was
learned.

| what you see | what it means | what to do |
|---|---|---|
| the expectile far above the bulk of the rows | a few rows far above it pull it, as the expectile is meant to | if a share of rows is the question, fit `quantile` instead |
| the ratio well off 1 | the relation drifts, so the rows before a row fit it poorly | give a finite `half_life`, or a window |
| `pred_<t>` null on the first row | `ridge=0` was given, and the fit waits for a row per coefficient | keep the default `ridge` |
| the 0.5 expectile equal to `ewridge`'s fit | at 0.5 the expectile is the least-squares mean | use `ewridge` for the mean, with its diagnostics |

Every parameter, among them `ridge`, `refit_rows` and `window_size`, is in
`expectile`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.expectile),
and each field in [OUTPUTS.md](../OUTPUTS.md#expectile).
