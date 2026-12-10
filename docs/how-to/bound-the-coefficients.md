<!-- kind: how-to -->
# Bound the coefficients

Constrain regression slopes to box bounds, a fixed sum (such as long-only portfolio weights), or exact linear equality equations. Use `coef_min`, `coef_max`, and `coef_sum` on `sgd`, `pa`, or `ewridge`, and use `constraints` for linear equations on `ewridge`, `rls`, or `rheon.gram.solve`.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The first example uses `df` (400 rows where `signal_a` and `signal_b` are noise and `y` is `1 + 2·x0 − x1` plus noise). The remaining examples generate synthetic data with NumPy.
- A model that supports the constraint type you need: `sgd`, `pa`, or `ewridge` for `coef_min`, `coef_max`, and `coef_sum`, or `ewridge`, `rls`, or `rheon.gram.solve` for linear equality `constraints`. See the API reference for [`rheon.spec.sgd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgd), [`rheon.spec.pa`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pa), [`rheon.spec.ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge), and [`rheon.spec.rls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rls).

## Bound the slopes of `sgd`

After every gradient step, `sgd` projects the slopes onto the nearest feasible point, guaranteeing that reported [coefficients](../GLOSSARY.md#fitting-a-model) satisfy all bounds after every learned row. The intercept always remains unconstrained. Bounds work with every `sgd` loss and learning-rate schedule listed in [`sgd`'s entry](../models/regression.md#sgd--stochastic-gradient-descent).

**Use `coef_min` and `coef_max` (a scalar or one value per feature, with `-inf`/`inf` for unbounded sides) together with `coef_sum` for a fixed total:**

| setting | constraint expressed |
|---|---|
| `coef_min=0, coef_sum=1` | long-only, fully invested portfolio weights |
| `coef_min=0` alone | non-negative slopes |
| `coef_min` equal to `coef_max` | a slope pinned to a known constant |

1. **Set `coef_min` and `coef_max`** as a single scalar for all slopes or a list with one entry per feature.
2. **Set `coef_sum`** when the slopes must sum to a fixed constant.
3. **Fit with `bank.fit_predict(...)` or a query's `rheon.fit_predict(...)`.** Each row's `coef` field lists the intercept followed by the bounded slopes.

This example enforces non-negative weights summing to 1 on `df` from [Example data](../EXAMPLE-DATA.md):

```python
portfolio = rp.spec.sgd(
    "portfolio", targets=["y"], features=["signal_a", "signal_b", "x0"], half_life=200.0,
    loss="squared",              # works with any sgd loss
    learning_rate=0.01,
    schedule="constant",         # supports "inv_scaling" and "adagrad"
    clip_gradient=1e3,           # default gradient clip
    coef_min=0.0,                # enforce non-negative slopes
    coef_sum=1.0,                # enforce slopes summing to 1
    coef_every=0,
)
fit = rp.ModelBank([portfolio]).fit_predict(df)
last = fit["portfolio"].struct.field("coef").drop_nulls()[-1]
assert min(last[1:]) >= 0.0 and abs(sum(last[1:]) - 1.0) < 1e-12   # verify bounds on final row's slopes
```

## Bound the slopes of `pa`, with a small `c`

`pa` accepts the exact same `coef_min`, `coef_max`, and `coef_sum` parameters as `sgd`. On each row, `pa` takes the smallest step that brings the prediction within its margin, capped by `c` under the default `mode="pa1"`.

**Always lower `c` when bounding `pa`.** Projection prevents a step from reaching a true parameter vector that lies outside the feasible set, causing `pa` to bounce repeatedly against the boundary. A small `c` dampens that oscillation.

1. **Pass `coef_min`, `coef_max`, and `coef_sum` to `pa`** just as in `sgd`.
2. **Lower `c` from its default `1` to a smaller value** such as `0.01`.

This example plants true weights `0.9` and `0.6` (summing to `1.5`, outside `coef_sum=1`). The least-squares projection onto `a + b = 1` is `0.65` and `0.35` (subtracting half the `0.5` excess from each weight). The script compares final weights and standard deviation over the last 5,000 rows for `pa` at `c=1`, `pa` at `c=0.01`, and `sgd`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate y = 0.9*a + 0.6*b + noise (unconstrained sum 1.5 exceeds coef_sum=1).
rng = np.random.default_rng(12)
n = 20_000
a, b, e = rng.standard_normal((3, n))
pl.DataFrame({"a": a, "b": b, "y": 0.9 * a + 0.6 * b + 0.3 * e}).write_parquet("weights.parquet")

# Compare pa (default c=1 vs. c=0.01) and sgd under non-negative unit-sum bounds.
bounds = dict(targets=["y"], features=["a", "b"], half_life=float("inf"), coef_min=0.0, coef_sum=1.0, coef_every=0)
specs = [rp.spec.pa("pa_c1", **bounds), rp.spec.pa("pa_c001", c=0.01, **bounds), rp.spec.sgd("sgd", **bounds)]
out = pl.scan_parquet("weights.parquet").rheon.fit_predict(specs).collect()

# Report final weights and how much a's weight wanders across the last 5,000 rows.
print("closest allowed: a 0.650, b 0.350")
for name in ("pa_c1", "pa_c001", "sgd"):
    coef = out[name].struct.field("coef")
    _, w_a, w_b = coef[-1]
    wander = coef.list.get(1)[-5_000:].std()
    print(f"{name:>7}: a {w_a:.3f}, b {w_b:.3f}, sum {w_a + w_b:.3f}; a's weight wanders by {wander:.3f}")
```

```text
closest allowed: a 0.650, b 0.350
  pa_c1: a 0.811, b 0.189, sum 1.000; a's weight wanders by 0.151
pa_c001: a 0.722, b 0.278, sum 1.000; a's weight wanders by 0.038
    sgd: a 0.683, b 0.317, sum 1.000; a's weight wanders by 0.028
```

All three fits hold the sum at `1.000`, yet `pa` at the default `c` wanders by `0.15` along the boundary. Cutting `c` to `0.01` trims that wander to a quarter (`0.038`).

## Bound the slopes of `ewridge`

**`ewridge` solves the bounded ridge quadratic program exactly at every solve**, avoiding the step-by-step boundary jitter of `sgd` and `pa`. Bounds apply in the features' original units even when `standardize=True`, and the intercept stays free.

1. **Pass `coef_min`, `coef_max`, and `coef_sum` to `ewridge`** just as in `sgd`.
2. **Omit incompatible options.** Because the active boundary set can change from row to row, `ewridge` refuses box or sum bounds alongside `emit_se_coef`, `emit_robust_se`, `emit_error_inflation`, `emit_influence`, `feature_sets`, `evidence=True`, and `constraints`.

This example fits `ewridge` on `weights.parquet` under the same bounds:

```python
# Fit exact bounded ridge on the same stream and measure boundary stability.
bounded = rp.spec.ewridge("ewridge", **bounds)
out = pl.scan_parquet("weights.parquet").rheon.fit_predict([bounded]).collect()

# Inspect final weights and stability over the last 5,000 rows.
coef = out["ewridge"].struct.field("coef")
_, w_a, w_b = coef[-1]
wander = coef.list.get(1)[-5_000:].std()
print(f"ewridge: a {w_a:.3f}, b {w_b:.3f}, sum {w_a + w_b:.3f}; a's weight wanders by {wander:.3f}")
```

```text
ewridge: a 0.648, b 0.352, sum 1.000; a's weight wanders by 0.001
```

`ewridge` lands within `0.002` of the theoretical optimum (`0.650`, `0.350`) with a standard deviation of just `0.001`, compared with `0.028` for `sgd`.

## Hold the slopes to linear equations with `constraints`

**`constraints=(R, r)` enforces exact linear equations `R·β = r` on the slopes, with one row per equation and one column per feature.** Both `ewridge` and `rls` solve the constrained system exactly online, and `rheon.gram.solve` applies the same constraints offline to a saved Gram. The intercept remains free. Unlike inequality bounds, linear equality constraints preserve standard errors: `se_coef` reflects the constrained fit.

1. **Encode each equation as a row of `R` paired with its right-hand side in `r`.** For example, `([[1.0, 1.0]], [1.0])` forces the two slopes to sum to 1, and `([[1.0, -1.0]], [0.0])` forces them to be equal. `R` must have full row rank and at most as many rows as features.
2. **Pass `constraints` to `ewridge` or `rls`.** On `ewridge`, `constraints` cannot be combined with `coef_min`, `coef_max`, `coef_sum`, `feature_sets`, or `evidence=True`.
3. **Apply constraints offline with `rheon.gram.solve`** on the Gram returned by `bank.gram(...)`.

This example enforces `a + b = 1` online with `ewridge` and `rls` and offline with `rheon.gram.solve`:

```python
import rheon.gram

# 1 & 2. Enforce a + b = 1 online on ewridge (with standard errors) and on rls.
equal_to_one = ([[1.0, 1.0]], [1.0])
free = dict(targets=["y"], features=["a", "b"], half_life=float("inf"), coef_every=0)
bank = rp.ModelBank([
    rp.spec.ewridge("ewridge_eq", constraints=equal_to_one, emit_se_coef=True, **free),
    rp.spec.rls("rls_eq", constraints=equal_to_one, **free),
])
out = bank.fit_predict(pl.read_parquet("weights.parquet"))
for name in ("ewridge_eq", "rls_eq"):
    _, w_a, w_b = out[name].struct.field("coef")[-1]
    print(f"{name:>10}: a {w_a:.3f}, b {w_b:.3f}, sum {w_a + w_b:.3f}")
print("a's standard error:", f"{out['ewridge_eq'].struct.field('se_coef')[-1][1]:.4f}")

# 3. Solve the same equality constraint offline from the fitted Gram.
_, w_a, w_b = rheon.gram.solve(bank.gram("ewridge_eq")[0], constraints=equal_to_one)
print(f"gram.solve: a {w_a:.3f}, b {w_b:.3f}")
```

```text
ewridge_eq: a 0.648, b 0.352, sum 1.000
    rls_eq: a 0.648, b 0.352, sum 1.000
a's standard error: 0.0023
gram.solve: a 0.648, b 0.352
```

All three fits agree to three decimals. Because both unconstrained slopes are positive here, `a + b = 1` gives the exact same solution as `coef_sum=1.0`.

## Key parameters

Control box bounds, fixed-sum simplexes, linear equalities, and boundary damping with these parameters:

| parameter | default | effect |
|---|---|---|
| `coef_min` / `coef_max` | `None` | Lower and upper bounds on slopes (scalar or one value per feature, with `-inf`/`inf` for open sides); supported on `sgd`, `pa`, and `ewridge`. The intercept stays free. |
| `coef_sum` | `None` | Fixed sum enforced across all slopes (`sgd`, `pa`, `ewridge`). Pair with `coef_min=0.0` for non-negative portfolio weights. |
| `c` (`pa`) | `1.0` | Maximum step size under `mode="pa1"`. Lower it (such as `0.01`) to stop bounded `pa` slopes from oscillating along active boundaries. |
| `constraints` | `None` | Pair `(R, r)` enforcing exact linear equations `R·β = r` on slopes (`ewridge`, `rls`, `rheon.gram.solve`). Preserves `se_coef` on `ewridge`. |
| `standardize` | `True` (`sgd`, `pa`), `False` (`ewridge`) | Scales features internally before solving; all bounds and `constraints` still apply in original feature units. |

## Check the result

**Emit coefficients with `coef_every=0` and verify that every constraint holds.** In `coef`, index 0 holds the intercept and the remaining entries hold the slopes. Every slope stays within `[coef_min, coef_max]`, sums to `coef_sum` when set (as checked by the `assert` in the first recipe), and satisfies `R·β = r` under `constraints`.

| what you see | what it means | what to do |
|---|---|---|
| `pa` slopes wander widely along the boundary | default `c=1.0` takes oversized steps when the unconstrained optimum lies outside the bounds | lower `c` (such as `0.01`) or switch to `ewridge` for an exact quadratic-program solve |
| `ValueError` combining `coef_min`/`coef_max`/`coef_sum` with `emit_se_coef` or `evidence=True` | active inequality boundaries shift across rows, invalidating unconstrained variance formulas | drop the incompatible options, or express pure linear equalities with `constraints` where `emit_se_coef=True` works |
| `ValueError` naming `constraints` shape or rank | `R` has the wrong column count, more rows than features, or linearly dependent rows | give `R` one column per feature (excluding the intercept) with linearly independent rows |
| `ValueError` saying bounds have no feasible point | `coef_min` exceeds `coef_max`, or `coef_sum` falls outside the sum of `[coef_min, coef_max]` | check each bound's sign and verify that the feasible region is non-empty |

When you want soft shrinkage toward zero rather than hard bounds, use `lasso` or `ftrl` ([Choose columns on the lasso path](choose-columns-on-the-lasso-path.md)); for a non-decreasing curve on one feature, switch to [`isotonic`](../models/regression.md#isotonic--a-monotone-function-of-one-feature).

## Next steps

Extend this workflow with these related guides and references:

- [Choose a ridge and a half-life](choose-a-ridge-and-half-life.md) — tune `ewridge` shrinkage and decay jointly via `rp.eval.grid_search`.
- [Fit a ridge from a Gram](fit-a-ridge-from-a-gram.md) — solve constrained or bounded ridge fits offline from saved Grams with `rheon.gram.solve`.
- [`ewridge` reference](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) — exact equations for bounded ridge and linear equality constraints.
- [`sgd` reference](../models/regression.md#sgd--stochastic-gradient-descent) — losses, schedules, and projected gradient steps.
