<!-- kind: how-to -->
# Fit a generalized linear model

Predict targets with natural bounds or mean-dependent variance—counts (`"poisson"`), strictly positive amounts like prices or durations (`"gamma"`), `0/1` targets and proportions (`"binomial"`), or zero-inflated positive amounts like insurance claims (`"tweedie"`). Use `glm` to fit online iteratively reweighted least squares (Fisher scoring) with no learning rate to tune, returning out-of-sample mean predictions directly on the target's valid scale.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipe (which generates its own Parquet input).
- Feature columns and a target column within its family's valid domain, ordered by [clock](../GLOSSARY.md#time). Any out-of-domain value (such as `0` under `"gamma"`) raises an error naming the row.
- Familiarity with [`rp.spec.glm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.glm) parameters and the equations in [MODELS.md](../models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie). If you have very wide feature sets on a count target and prefer `O(k)` gradient steps in `sgd` (`loss="poisson"`) over Newton steps, see [Fit a count target](fit-a-count-target.md).

## Fit the model

`glm` takes one Fisher-scoring step per learned row and runs an adaptive doubling full refit on opening rows until leverage and sample size stabilize (bounded by `max_state_bytes` and `refit_budget`). Predictions always live on the target's original scale, so they stay strictly inside the family's range.

**Multi-target specs keep missing targets strictly isolated.** When you pass multiple targets to one `glm` spec, each target maintains its own feature mean squares (for the `ridge` penalty) and its own curvature matrix solely from rows where that target is non-null. A row where target B is null never alters target B's penalty or solves its fit again—matching a single-target `glm` spec on target B to the bit.

1. **Select `family` to match the target's domain:**

   | target domain | `family` | default link |
   |---|---|---|
   | non-negative counts | `"poisson"` (default) | log |
   | strictly positive amounts (prices, sizes, durations) | `"gamma"` | log |
   | `0/1` values or proportions in `[0, 1]` | `"binomial"` | logit |
   | non-negative amounts with exact zeros | `"tweedie"` | log |
   | counts more spread than a Poisson's, `Var(y) = μ + αμ²` | `"negative_binomial"` (with `alpha`) | log |
   | strictly positive amounts with a long right tail, `Var(y) ∝ μ³` | `"inverse_gaussian"` | log |

2. **For `"tweedie"`, set `var_power` strictly between `1` and `2`** (default `1.5`), where variance scales as `μ^var_power`. A compound Poisson-Gamma claim total with Gamma shape `a` has exact power `(a + 2) / (a + 1)`.
3. **Keep the default link** (log for Poisson, Gamma, and Tweedie, or logit for binomial). Under a log link, each coefficient is the log multiplier per unit change in its feature.
4. **Set `half_life`** for drifting relationships, or `float("inf")` to weigh all rows equally.
5. **Run the bank and read `pred_<t>`** (the pre-row predicted mean) and `bank.coef()` (coefficients on the link scale).

This recipe simulates `50,000` rows with three targets—a Gamma amount, a binary `0/1` target (`outcome`), and a zero-inflated compound Poisson-Gamma claim total (`var_power=4/3`)—and fits all three families in one pass:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 50,000 rows for Gamma, binomial, and Tweedie targets on a single feature x.
rng = np.random.default_rng(9)
n = 50_000
x = rng.standard_normal(n)
# Generate each target from its planted link-scale linear combination and write to Parquet.
amount = rng.gamma(2.0, np.exp(1.0 + 0.4 * x) / 2.0)                 # Gamma(shape=2), log mean 1 + 0.4*x
outcome = (rng.random(n) < 1 / (1 + np.exp(1.0 - 0.8 * x))).astype(float)  # Bernoulli, log-odds -1 + 0.8*x
claims = rng.poisson(np.exp(0.2 + 0.5 * x) / 2.0)                    # Poisson claim count
claim = np.array([rng.gamma(2.0, 1.0, k).sum() for k in claims])     # sum of Gamma(2, 1) claims: log mean 0.2 + 0.5*x
pl.DataFrame({"x": x, "amount": amount, "outcome": outcome, "claim": claim}).write_parquet("glm.parquet")
print(f"share of claims at exactly 0: {(claim == 0).mean():.3f}")

# Fit one GLM spec per family (compound Poisson-Gamma with shape 2 has var_power = 4/3).
common = dict(features=["x"], half_life=float("inf"))
specs = [
    rp.spec.glm("gamma", targets=["amount"], family="gamma", **common),
    rp.spec.glm("binomial", targets=["outcome"], family="binomial", **common),
    rp.spec.glm("tweedie", targets=["claim"], family="tweedie", var_power=4 / 3, **common),
]
bank = rp.ModelBank(specs)
out = bank.fit_predict(pl.read_parquet("glm.parquet"))

# Inspect learned link-scale coefficients beside the planted values.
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

Every fitted coefficient lands within `0.01` of its planted value, and `"tweedie"` handles the `52.8%` exact zero claims that `"gamma"` would refuse.

## Key parameters

Control the target family, link function, Tweedie variance power, negative binomial `alpha`, offset, regularization, and startup refit budget on `rp.spec.glm` with these eight parameter groups:

| parameter | default | effect |
|---|---|---|
| `family` | `"poisson"` | Target distribution: `"poisson"` (counts), `"gamma"` (strictly positive), `"binomial"` (`[0, 1]`), `"tweedie"` (non-negative with zeros), `"negative_binomial"` (overdispersed counts), or `"inverse_gaussian"` (positive, long-tailed). |
| `link` | `"log"` (`"logit"` for `"binomial"`) | Mean-to-linear link (`"log"`, `"logit"`, `"probit"`, `"cloglog"`, `"inverse"`, `"power"`, `"identity"`, or `"sqrt"`); `"probit"` and `"cloglog"` are the binomial's, `"sqrt"` is the Poisson's, and `"identity"` works on every family except non-inverse-Gaussian Tweedie powers. |
| `var_power` | `1.5` (`"tweedie"` only) | Tweedie variance power strictly between `1` and `2` (`Var(y) ∝ μ^var_power`); refused on other families. |
| `alpha` | required for `"negative_binomial"` | The overdispersion `α > 0` in `Var(y) = μ + αμ²`, given rather than fitted; refused on other families. |
| `ridge` | `1.0` | L2 penalty scaled by each feature's mean square so predictions stay invariant to feature rescaling. |
| `refit_rows`, `refit_span` | adaptive (`max_state_bytes`) | Opening rows or clock span buffered for full Fisher-scoring startup refits; set `refit_rows=0` to disable startup refits. |
| `offset`, `exposure` | `None` | A column added to the linear index, or a column of exposures above `0` whose log is added: a count over a time at risk or a population goes in as a count with its `exposure`, not as a rate weighted by it. |
| `max_step`, `max_state_bytes` | `None` (`1.0` if refit off), `262144` (256 KB) | Newton step cap and per-group byte limit for startup refit buffers (`refit_budget` caps total MiB across groups at `320`; pass `refit_budget=float("inf")` on grouped streams if targets that reset after long gaps should run fresh refits). |

## Check the result

**Compare mean out-of-sample `pred_<t>` against mean observed target values.** With an intercept, a well-fitted GLM is calibrated in the mean, so predicted and observed averages should align closely after warm-up:

```python
# Verify post-warm-up mean calibration across all three GLM families.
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

All three families calibrate within `0.6%` of the observed target means.

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` naming a row outside the family's domain | a `0` under `"gamma"`, negative value under `"poisson"`/`"tweedie"`, or value outside `[0, 1]` under `"binomial"` | pick the matching family (`"tweedie"` for exact zeros), or replace invalid entries with null |
| `withheld_reason` reports `not_identified` on opening rows | `refit_rows=0` disabled startup refits, so the model waits until observations identify the level | wait for warm-up, or leave `refit_rows` at its adaptive default |
| predicted means diverge systematically from observed means | the link function mismatches the data, or relationships drift over time | pass a finite `half_life`, or add missing explanatory features |
| slopes shrink strongly toward `0` | a feature sits far from `0` relative to its spread, inflating its `ridge` mean-square penalty | center the feature before the bank, or lower `ridge` |
| `pred_<t>` turns null under `"inverse"`, `"power"`, `"identity"` or `"sqrt"` | domain-restricted links require `x'β` to stay strictly inside their valid range (`> 0`, or `(0, 1)` for binomial `"identity"`) | keep the default log or logit link, or center and bound the features |

For wide count or binary feature sets where `O(k)` gradient steps outperform `O(k²)` Fisher scoring, switch to `sgd(loss="poisson")` ([Fit a count target](fit-a-count-target.md)) or `ftrl` ([Choose `ftrl`'s penalties](choose-ftrl-penalties.md)). For explicit state-space drift with uncertainty on counts or probabilities, use `kalman` ([Filter counts or probabilities with Kalman](filter-counts-or-probabilities-with-kalman.md)).

## Next steps

Extend this workflow with related guides and references:

- [Fit a hazard model to time-to-event data](fit-a-hazard-model.md) — hazard ratios from a Poisson `glm` with an `exposure`, or a binomial `glm` under `link="cloglog"`.
- [Fit a count target](fit-a-count-target.md) — use `sgd(loss="poisson")` for fast `O(k)` gradient updates on wide count streams.
- [Filter counts or probabilities with Kalman](filter-counts-or-probabilities-with-kalman.md) — track drifting latent states on Poisson or binomial observations.
- [`glm` reference](../models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) — Fisher-scoring updates, startup refits, and link equations.
- [`glm` output fields](../OUTPUTS.md#glm) — every prediction, residual, and diagnostic column emitted by `glm`.
