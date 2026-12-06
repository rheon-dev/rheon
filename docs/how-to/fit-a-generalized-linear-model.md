<!-- kind: how-to -->
# Fit a generalized linear model

This how-to is for anyone whose target has a floor or a ceiling, or a
spread that grows with its mean. Such a target is a positive amount, such
as a price, a size or a duration, a 0/1 outcome or a proportion, or an
amount with exact zeros, such as an insurance claim. It fits `glm` with
the family that matches the target, reads its coefficients on the link's
scale, and checks its mean prediction against the target's mean.

## Prerequisites

These steps need the library and a target with features:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- A target in its family's range, and its feature columns, in
  [clock](../GLOSSARY.md#time) order. A value outside the range, such as a
  0 for the Gamma family, is refused with the row named.
- The parameters of
  [`rp.spec.glm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.glm),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie)
  gives the update and how the first rows are fitted. For a count, [Fit a
  count target](fit-a-count-target.md) compares `glm` with `sgd`.

## Fit the model

`glm` takes one Fisher-scoring step a row on the likelihood of every row
so far, and fits its first rows to convergence once they determine the
fit. Its prediction is the mean on the target's own scale, so it stays in
the family's range.

1. **Choose the family by the target:**

   | the target | `family` | its default link |
   |---|---|---|
   | a count | `"poisson"`, the default | log |
   | an amount above 0: a price, a size, a duration | `"gamma"` | log |
   | a 0/1 outcome, or a proportion from 0 to 1 | `"binomial"` | logit |
   | an amount that is 0 on some rows and above 0 on the rest | `"tweedie"` | log |

2. **For the Tweedie family, give `var_power` between 1 and 2.** Its
   variance is `μ^var_power`. A claim total that is a Poisson count of
   Gamma amounts of shape `a` has the power `(a + 2) / (a + 1)`. The
   default is 1.5.
3. **Keep the default link,** the log for every family but the binomial.
   Under the log link a coefficient is the log of the factor one unit of
   its feature multiplies the mean by.
4. **Give `half_life`** for a fit that follows a drifting relation, or
   `float("inf")` to weigh every row the same.
5. **Run the query, and read `pred_<t>`,** the mean before the row is
   learned, and `coef` for the fit.

This code fits a Gamma amount, a 0/1 outcome and a claim total with exact
zeros, each with its own family, on one feature:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Three targets on one feature x, each with its log mean (or log-odds) linear in x.
rng = np.random.default_rng(9)
n = 50_000
x = rng.standard_normal(n)
# The three targets, and the frame saved to a parquet file.
amount = rng.gamma(2.0, np.exp(1.0 + 0.4 * x) / 2.0)                 # Gamma of shape 2: log mean 1 + 0.4x
outcome = (rng.random(n) < 1 / (1 + np.exp(1.0 - 0.8 * x))).astype(float)  # log-odds -1 + 0.8x
claims = rng.poisson(np.exp(0.2 + 0.5 * x) / 2.0)                    # a Poisson count of claims,
claim = np.array([rng.gamma(2.0, 1.0, k).sum() for k in claims])     # each a Gamma of mean 2: log mean 0.2 + 0.5x
pl.DataFrame({"x": x, "amount": amount, "outcome": outcome, "claim": claim}).write_parquet("glm.parquet")
print(f"share of claims at exactly 0: {(claim == 0).mean():.3f}")

# 1 to 4. One spec a family; a claim total of Gamma amounts of shape 2 has the power 4/3.
common = dict(features=["x"], half_life=float("inf"))
specs = [
    rp.spec.glm("gamma", targets=["amount"], family="gamma", **common),
    rp.spec.glm("binomial", targets=["outcome"], family="binomial", **common),
    rp.spec.glm("tweedie", targets=["claim"], family="tweedie", var_power=4 / 3, **common),
]
bank = rp.ModelBank(specs)
out = bank.fit_predict(pl.read_parquet("glm.parquet"))

# 5. Each fit's coefficients, beside the planted ones.
print("planted: amount 1.0 + 0.4x, outcome -1.0 + 0.8x, claim 0.2 + 0.5x")
print(bank.coef().select("spec", "term", pl.col("coef").round(3)))
```

```text
share of claims at exactly 0: 0.528
planted: amount 1.0 + 0.4x, outcome -1.0 + 0.8x, claim 0.2 + 0.5x
shape: (6, 3)
┌──────────┬───────────┬────────┐
│ spec     ┆ term      ┆ coef   │
│ ---      ┆ ---       ┆ ---    │
│ str      ┆ str       ┆ f64    │
╞══════════╪═══════════╪════════╡
│ gamma    ┆ intercept ┆ 0.999  │
│ gamma    ┆ x         ┆ 0.395  │
│ binomial ┆ intercept ┆ -1.003 │
│ binomial ┆ x         ┆ 0.806  │
│ tweedie  ┆ intercept ┆ 0.21   │
│ tweedie  ┆ x         ┆ 0.495  │
└──────────┴───────────┴────────┘
```

Each coefficient is within 0.01 of the one planted. Half the claims are
exactly 0, which the Gamma family would refuse and the Tweedie fits.

## Check the result

**Hold the mean prediction against the target's mean.** With an
intercept, a fit near its maximum predicts the target's mean, so the two
should agree on the rows after the start:

```python
late = out.slice(5_000)
for name, target in (("gamma", "amount"), ("binomial", "outcome"), ("tweedie", "claim")):
    pred = late[name].struct.field(f"pred_{target}")
    print(f"{target}: mean predicted {pred.mean():.4f}, mean observed {late[target].mean():.4f}")
```

```text
amount: mean predicted 2.9433, mean observed 2.9435
outcome: mean predicted 0.2951, mean observed 0.2934
claim: mean predicted 1.3991, mean observed 1.3966
```

Each mean prediction is within 0.6% of the target's mean.

| what you see | what it means | what to do |
|---|---|---|
| an error naming a row whose target is outside the family's range | a 0 under the Gamma, or a value past 0 to 1 under the binomial | choose the family that holds it: the Tweedie for exact zeros |
| `withheld_reason` `not_identified` on the first rows | `refit_rows=0` was given, and the rows do not yet identify the level | wait, or leave `refit_rows` at its default |
| the predicted mean well off the observed | a link that does not fit, or a relation that drifts | give a finite `half_life`, or add the feature the mean depends on |
| coefficients pulled toward 0 | a feature far from 0 against its spread: the ridge's pseudo-rows count its level | center the feature, or lower `ridge` |
| `pred_<t>` null under `link="inverse"` or `"power"` | those links give a mean only where `x'β` is above 0 | keep the log link |

Every parameter, among them `ridge`, `refit_rows`, `refit_span` and
`max_step`, is in `glm`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.glm),
and each field in [OUTPUTS.md](../OUTPUTS.md#glm).
