<!-- kind: how-to -->
# Track a count's or a probability's drifting coefficients

This how-to is for anyone whose target is a count, such as orders an hour,
or a 0/1 target, such as whether an ad was clicked, and whose coefficients move over time.
It fits `kalman` with a Poisson or binomial `family`, through an extended
(`filter="ekf"`) or unscented (`filter="ukf"`) Kalman filter, and chooses
how fast its coefficients may drift from the stream's own errors.

## Prerequisites

These steps need the library and the stream:

- rheon installed with Polars, and numpy for the recipes. Each recipe
  builds its own data and saves it to a parquet file.
- The target as a column of counts (0 or more) or of values between 0
  and 1, and the features as columns, in [clock](../GLOSSARY.md#time)
  order.
- The parameters of
  [`rheon.spec.kalman`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#nonlinear-observations-ekf-and-ukf) gives the
  nonlinear filters' update equations.
- [Choose a Kalman filter's drift speed](choose-a-kalman-drift-speed.md)
  for the linear filter, which a target of any real value takes.

## Track a count's rate

Under `family="poisson"` the filter predicts a count's mean as
`exp(c + b x)`, a log-linear rate, and lets each coefficient drift as a
random walk. `q` sets how fast: it is the variance each coefficient's step
adds per clock unit, on the scale of the log rate, with a slope per
standard deviation of its feature. A larger `q` follows a coefficient that
moves faster, and averages fewer rows.

1. **Give `family="poisson"` and `filter="ekf"`.** The link is the log by
   default. `filter="ukf"` is the unscented filter, which reads the link at
   three points of the index's spread instead of at its mean.
2. **Give `q` one value per coefficient, the intercept first.** Under a
   nonlinear family `q` is required, and `coef_half_life` is refused.
3. **Give `half_life`.** It decays the features' standardization, not the
   coefficients: `float("inf")` weighs every row's moments the same.
4. **Run one spec per value of `q`, beside a `glm` of fixed
   coefficients,** and compare their errors on the same rows.

This code draws 4,000 hours of orders, whose rate rises with a promotion's
size `x` by a slope that grows from 0.2 to 1.2:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Orders an hour, at a rate exp(1.5 + b x), where b grows from 0.2 to 1.2.
rng = np.random.default_rng(23)
n = 4_000
x = rng.uniform(-1.0, 1.0, n)
slope = np.linspace(0.2, 1.2, n)
orders = rng.poisson(np.exp(1.5 + slope * x)).astype(float)
pl.DataFrame({"x": x, "orders": orders}).write_parquet("orders.parquet")

# 1 to 4. A Poisson regression of fixed coefficients, and the filter at three drift speeds.
inf = float("inf")
specs = [rp.spec.glm("fixed", targets=["orders"], features=["x"], family="poisson", half_life=inf, coef_every=0)]
for q in (1e-6, 1e-5, 1e-4):
    specs.append(rp.spec.kalman(f"q={q:g}", targets=["orders"], features=["x"], family="poisson",
                                filter="ekf", q=[q, q], half_life=inf, coef_every=0))
out = pl.scan_parquet("orders.parquet").rheon.fit_predict(specs).collect()

# Each spec's mean squared error after row 200, and its slope beside the true one.
for spec in specs:
    name = spec["name"]
    mse = (out[name].struct.field("resid_orders").slice(200) ** 2).mean()
    coef = out[name].struct.field("coef")
    slopes = ", ".join(f"{coef[i][1]:.2f} (true {slope[i]:.2f})" for i in (1_000, 3_999))
    print(f"{name}: error {mse:.2f}, slope at rows 1,000 and 3,999: {slopes}")
```

```text
fixed: error 5.75, slope at rows 1,000 and 3,999: 0.30 (true 0.45), 0.70 (true 1.20)
q=1e-06: error 5.00, slope at rows 1,000 and 3,999: 0.33 (true 0.45), 1.07 (true 1.20)
q=1e-05: error 4.94, slope at rows 1,000 and 3,999: 0.36 (true 0.45), 1.17 (true 1.20)
q=0.0001: error 5.02, slope at rows 1,000 and 3,999: 0.37 (true 0.45), 1.21 (true 1.20)
```

The filter at `q=1e-5` errs least. Its slope ends at 1.17, against a true
1.20, where the fixed fit's reads 0.70: the fixed fit averages every row
so far, so it falls further behind with every row. At `q=1e-6` the
filter moves too slowly, and at `q=1e-4` it averages too few rows. Most
of each error is the counts' own noise, whose variance is their mean,
about 5 here, so the differences between the filters are small beside it.

## Track a probability

Under `family="binomial"` the filter predicts the probability that the
target is 1 as `1 / (1 + exp(-(c + b x)))`, the logit link. The steps are the same as
for a count: the family, a filter and `q`.

1. **Give `family="binomial"` and `filter="ukf"` or `"ekf"`.** The target
   is 0 or 1, or a proportion between them.
2. **Choose `q` from the errors after a known change,** if the stream has
   one. A small `q` keeps a coefficient that holds still steady, and a
   large one moves to a new value sooner.

This code draws 6,000 rows of clicks, where the effect of a feature `x`
on the click's probability turns from 1.0 to −0.5 at row 3,000:

```python
# The effect of x turns from 1.0 to -0.5 at row 3,000.
rng = np.random.default_rng(24)
n = 6_000
x = rng.standard_normal(n)
effect = np.where(np.arange(n) < 3_000, 1.0, -0.5)
clicked = (rng.random(n) < 1 / (1 + np.exp(1.0 - effect * x))).astype(float)
pl.DataFrame({"x": x, "clicked": clicked}).write_parquet("clicks.parquet")

# 1 and 2. The unscented filter at a slow and a fast drift, and the extended one at the fast.
specs = [
    rp.spec.kalman(f"{flt} q={q:g}", targets=["clicked"], features=["x"], family="binomial",
                   filter=flt, q=[q, q], half_life=inf, coef_every=0)
    for flt, q in (("ukf", 1e-6), ("ukf", 1e-4), ("ekf", 1e-4))
]
out = pl.scan_parquet("clicks.parquet").rheon.fit_predict(specs).collect()

# The log loss on the 500 rows after the change, and the slope 200 rows and 3,000 rows after it.
y = out["clicked"].slice(3_000, 500)
for spec in specs:
    name = spec["name"]
    p = out[name].struct.field("pred_clicked").slice(3_000, 500)
    loss = -(y * p.log() + (1 - y) * (1 - p).log()).mean()
    coef = out[name].struct.field("coef")
    print(f"{name}: log loss {loss:.3f}, slope {coef[3_200][1]:.2f} then {coef[5_999][1]:.2f}")
```

```text
ukf q=1e-06: log loss 0.731, slope 0.88 then -0.22
ukf q=0.0001: log loss 0.616, slope 0.27 then -0.68
ekf q=0.0001: log loss 0.616, slope 0.26 then -0.67
```

Two hundred rows after the change, the fast filters' slope has moved
from 1.0 to 0.27 on its way to −0.5, and the slow one's still reads
0.88. On the last row the slow filter's slope is −0.22, still short of
the true −0.5, and the fast filters' is −0.68: a fast filter averages
fewer rows, so its slope wanders further about the true one. The
unscented and extended filters agree to 0.01 on this stream.

## Check the result

**Compare each spec's error with a fit of fixed coefficients on the same
rows.** A filter that errs no less than the fixed fit has a `q` too large
to average the noise, or the coefficients do not move. **Read `coef` with
`coef_every=0` against what you know of the stream,** such as a promotion
or a change of price.

| what you see | what it means | what to do |
|---|---|---|
| an error that names `q` and says it is not set | a nonlinear family has no default drift | give `q`, one value per coefficient, the intercept first |
| an error that `coef_half_life` cannot be used with the family | a half-life's gain assumes the same information on every row, which a count's or a probability's variance breaks | give `q` instead |
| an error that names a row and its value | a count is negative, or a binomial target is outside 0 to 1 | set the target null on that row, or choose another `family` |
| an error that `filter="linear"` applies only to `family="gaussian"` | the default filter is exact only for a linear observation | give `filter="ekf"` or `"ukf"` |
| a slope that wanders while the effect holds still | `q` is too large | try a `q` ten times smaller, and compare the errors |
| a slope that reaches a new value thousands of rows late | `q` is too small | try a `q` ten times larger |

`kalman`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman)
gives every family, link and filter setting. [Nonlinear observations (EKF
and UKF)](../MODELS.md#nonlinear-observations-ekf-and-ukf) gives the two
filters' update equations, and how they were measured against the exact
posterior.
[Fit a count target](fit-a-count-target.md) fits a count whose
coefficients hold still, and [Fit a generalized linear
model](fit-a-generalized-linear-model.md) a probability or a positive
amount whose coefficients hold still.
