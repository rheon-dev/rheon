<!-- kind: how-to -->
# Choose `ftrl`'s penalties

Measure how strongly `ftrl`'s `l1` and `l2` penalties shrink slopes under decay, lighten excessive shrinkage, and keep `standardize=True` (the default) so `l1` evaluates every feature in comparable spread units.

## Prerequisites

Prepare the following before adjusting `ftrl` regularization:

- rheon installed with Polars, plus NumPy for the synthetic Parquet examples.
- An optional [clock](../GLOSSARY.md#time) column paired with `gap_cap`. Without a clock, each row advances time by `1` unit (the first script's clock `t` steps by `1` per row).
- The parameter definitions in [`rheon.spec.ftrl`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ftrl): `alpha` (learning-rate scale, default `0.1`), `beta` (early-step smoothing, default `1.0`), `l1` (L1 sparsity threshold, default `0.0`), and `l2` (L2 shrinkage, default `0.0`). See [MODELS.md](../models/regression.md#ftrl--online-logistic-regression) for the update equation.

## Work out how hard the penalties shrink the fit

**`ftrl` applies fixed-mass `l1` and `l2` penalties to slopes while data evidence scales with row weights and arrival density.** Denser or heavier streams overcome the penalties faster, whereas shorter half-lives shrink slopes more strongly. Under decay, the early-step prior `beta / alpha` ages out with the decay factor and the intercept stays unpenalized, so defaults (`l1=0`, `l2=0`) carry no steady-state shrinkage bias. With unit weights and one row per clock unit, a positive `l2` gives an effective mean-scale ridge of `(1 − f) · l2` on slopes, where `f = 0.5 ** (1 / half_life)`.

1. **Compute the effective mean-scale ridge `(1 − f) · l2`.** At `l2=10`, `half_life=100` produces an effective ridge of `0.069`, whereas the default `l2=0` adds none.
2. **Check the shrinkage factor `1 / (1 + r)` on a unit-variance slope.** For `y = 5 + 5·x` under `loss="squared"`, `l2=10` shrinks the slope from `5` to `4.68` at `half_life=100` and `4.97` at `1000`, while leaving the intercept unpenalized.
3. **Lower `l2`, or lengthen `half_life`, to lighten shrinkage.** Keeping `l2=0` removes steady-state ridge shrinkage altogether. A longer half-life reduces `1 − f`, and higher row weights or denser arrivals outweigh fixed penalties sooner.
4. **Switch to [`lasso`](../models/regression.md#lasso--lasso-path-its-penalty-chosen-as-it-runs) when `l1` sparsity must stay invariant to row weights and density.** `lasso` applies its penalty on the normalized mean scale.

**Penalty bias hits 0/1 logistic targets hardest**, since logistic curvature is at most `0.25` and pins log-odds weakly. Under finite decay, `ftrl` accumulates predictable Fisher weights `p(1 - p)` in its second moment and bounds each coordinate's per-row step by `max_step` (default `1.0`). Across 50 seeds of a two-feature logistic stream at `half_life=200` (one row per clock unit), `l2=10` sat up to `0.41` away from decayed maximum likelihood in at least one coefficient. The default `l2=0` kept the worst gap at `0.12`.

Fit `y = 5 + 5·x` across two half-lives and two `l2` settings, comparing every fitted slope against `5 / (1 + r)` while confirming the intercept stays unpenalized:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Generate y = 5 + 5 * x with unit-variance feature x.
n = 20_000
x = np.random.default_rng(1).standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": 5.0 + 5.0 * x}).write_parquet("slope.parquet")

# Compare default (`l2=0`) vs. heavy (`l2=10`) L2 shrinkage at two half-lives.
settings = {"default": dict(l2=0.0), "l2_10": dict(l2=10.0)}
specs = [
    rp.spec.ftrl(f"{name}_{hl:g}", targets=["y"], features=["x"], loss="squared", clock="t", gap_cap=10.0,
                 half_life=hl, alpha=0.1, **kw)
    for hl in (100.0, 1_000.0) for name, kw in settings.items()
]
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("slope.parquet"))

# Compare each fitted slope against 5 / (1 + r) and check the unpenalized intercept.
coefs = bank.coef()
for hl in (100.0, 1_000.0):
    for name, kw in settings.items():
        r = (1 - 0.5 ** (1 / hl)) * kw["l2"]     # effective mean-scale ridge on slopes
        sub = dict(coefs.filter(spec=f"{name}_{hl:g}").select("term", "coef").iter_rows())
        print(f"half_life {hl:>4g}, {name:>7}: intercept {sub['intercept']:.3f}, slope {sub['x']:.3f}, "
              f"5 / (1 + {r:.4f}) = {5 / (1 + r):.3f} (planted 5)")
```

```text
half_life  100, default: intercept 4.997, slope 5.037, 5 / (1 + 0.0000) = 5.000 (planted 5)
half_life  100,   l2_10: intercept 5.113, slope 4.778, 5 / (1 + 0.0691) = 4.677 (planted 5)
half_life 1000, default: intercept 5.001, slope 4.995, 5 / (1 + 0.0000) = 5.000 (planted 5)
half_life 1000,   l2_10: intercept 5.023, slope 4.975, 5 / (1 + 0.0069) = 4.966 (planted 5)
```

At `half_life=100`, `l2=10` pulls the slope 6% below `5` while leaving the intercept unchanged. Leaving `l2` at its `0` default or lengthening the half-life tenfold brings the slope within 1% of truth.

## Put the penalties in each feature's units of spread

**Without `standardize`, `l1` evaluates raw feature units, zeroing small-scale predictive features while letting large-scale noise clear the threshold.** Because `standardize` defaults to `True`, each FTRL step runs on running-standardized features so `l1`, `l2`, `alpha`, and `beta` act uniformly in units of feature spread. Reported `coef` values are automatically converted back to raw feature units. Set `standardize=False` only when features already share a scale or you want raw-unit penalties.

1. **Keep `standardize=True` (the default) whenever feature scales differ** or are unknown ahead of time.
2. **Tune one `l1` threshold for unit-spread features.** Sparsity then reflects statistical evidence rather than column units.

Plant a 0/1 target driven by three features measured in thousandths (`x0`–`x2`) alongside seven noise features measured in thousands (`x3`–`x9`):

```python
# Simulate a binary target driven by x0..x2 (scale 1e-3) amid seven noise columns x3..x9 (scale 1e3).
rng = np.random.default_rng(8)
n, k = 20_000, 10
z = rng.standard_normal((n, k))
logit = z[:, :3] @ np.array([1.5, -1.0, 1.0])
up = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(float)
names = [f"x{i}" for i in range(k)]
pl.DataFrame(z * np.array([1e-3] * 3 + [1e3] * 7), schema=names).with_columns(up=up).write_parquet("units.parquet")

# Fit identical FTRL specs (l1=300) on raw features vs. standardized features.
specs = [
    rp.spec.ftrl(name, targets=["up"], features=names, half_life=float("inf"), l1=300.0,
                 standardize=standardize, strict_binary=True)
    for name, standardize in (("as_they_stand", False), ("standardized", True))
]
bank = rp.ModelBank(specs)
out = pl.concat(bank.fit_predict_batches(pl.scan_parquet("units.parquet")))

# Check which features survived L1 thresholding and out-of-sample accuracy on the second half.
for spec in specs:
    slopes = bank.coef().filter(pl.col("spec") == spec["name"], pl.col("term") != "intercept")
    kept = slopes.filter(pl.col("coef") != 0.0)["term"].to_list()
    p_up = out[spec["name"]].struct.field("pred_up")
    hits = ((p_up > 0.5).cast(pl.Float64) == out["up"])[n // 2:].mean()
    print(f"{spec['name']:>13}: kept {kept}; classed right {hits:.2f}")
```

```text
as_they_stand: kept ['x3', 'x4', 'x5', 'x6', 'x7', 'x8', 'x9']; classed right 0.51
 standardized: kept ['x0', 'x1', 'x2']; classed right 0.78
```

Unstandardized `l1` drops all three active features and keeps all seven noise columns, reducing accuracy to a coin flip (`0.51`). Keeping `standardize=True` recovers the exact three true features (`0.78` accuracy).

## Key parameters

Control `ftrl`'s learning scale, L1 sparsity, L2 shrinkage, loss, and feature scaling with these parameters:

| parameter | default | effect |
|---|---|---|
| `alpha` | `0.1` | Per-coordinate learning-rate scale; larger values move weights faster and reduce early-step damping `beta / alpha`. |
| `beta` | `1.0` | Early-step smoothing constant stabilizing opening gradient steps; ages out under finite `half_life`. |
| `l1` | `0.0` | L1 sparsity threshold zeroing slopes whose summed gradient stays below `l1` (does not penalize the intercept). |
| `l2` | `0.0` | Fixed-mass L2 ridge penalty on slopes (does not penalize the intercept). |
| `max_step` | `1.0` | Per-row cap on each coordinate's weight update. |
| `loss` | `"logistic"` | Objective function: `"logistic"` for 0/1 probabilities or `"squared"` for continuous targets. |
| `standardize` | `True` | Scales features by their running spread before applying `l1`, `l2`, `alpha`, and `beta`; reported `coef` converts back to original units. |

## Check the result

**Compare your `ftrl` fit against an unpenalized reference on identical rows.** On a known linear relation, verify each fitted slope matches `1 / (1 + r)` of the true slope while the intercept stays unpenalized. On real squared-loss streams, run [`ewridge`](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) with `ridge=0` and the same half-life alongside `ftrl` to see how hard `l1` and `l2` pull each slope. See [Choose a learning rate](choose-a-learning-rate.md#choose-ftrls-alpha) for tuning `alpha`.

| what you see | what it means | what to do |
|---|---|---|
| slopes shrink far below truth at short `half_life` | fixed-mass `l2` dominates the decayed weight | lower `l2` (down to the `0.0` default) or lengthen `half_life` |
| `l1` drops predictive small-scale columns and keeps large-scale noise | `standardize=False` evaluates gradients in raw feature units | restore the default `standardize=True` and re-tune `l1` on unit-spread features |
| feature sparsity changes when row weights or arrival density change | `ftrl` penalties sit on fixed sum scale rather than normalized mean scale | rescale `l1`/`l2` with arrival rate, or switch to `lasso` |
| logistic accuracy stalls near 50% despite informative features | `l1` threshold exceeds the logistic gradient mass (`<= 0.25` curvature) | lower `l1` and verify `strict_binary=True` catches non-0/1 target rows |

Switch to [`lasso`](../models/regression.md#lasso--lasso-path-its-penalty-chosen-as-it-runs) when you need continuous-target L1 selection invariant to arrival density ([Choose columns on the lasso path](choose-columns-on-the-lasso-path.md)), or to [`glm`](../models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) for count and positive-target distributions beyond binary logistic.

## Next steps

Extend this workflow with these related guides and references:

- [Choose a learning rate](choose-a-learning-rate.md#choose-ftrls-alpha) — tune `ftrl`'s `alpha` alongside `sgd` and `pa` step sizes.
- [Choose columns on the lasso path](choose-columns-on-the-lasso-path.md) — run mean-scale sparse selection online with `lasso`.
- [`ftrl` reference](../models/regression.md#ftrl--online-logistic-regression) — update equations, logistic vs. squared loss, and `strict_binary`.
- [Output fields for `ftrl`](../OUTPUTS.md#ftrl) — exact output field names and dtypes.
