<!-- kind: how-to -->
# Choose `ftrl`'s penalties

Measure how strongly `ftrl`'s `beta`, `l1`, and `l2` penalties shrink coefficients under decay, lighten excessive shrinkage, and enable `standardize=True` so `l1` evaluates every feature in comparable spread units.

## Prerequisites

Prepare the following before adjusting `ftrl` regularization:

- rheon installed with Polars, plus NumPy for the synthetic Parquet examples.
- An optional [clock](../GLOSSARY.md#time) column paired with `gap_cap`. Without a clock, each row advances time by `1` unit (the first script's clock `t` steps by `1` per row).
- The parameter definitions in [`rheon.spec.ftrl`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ftrl): `alpha` (learning-rate scale, default `0.1`), `beta` (smoothing, default `1.0`), `l1` (L1 sparsity threshold, default `0.0`), and `l2` (L2 shrinkage, default `1.0`). See [MODELS.md](../models/regression.md#ftrl--online-logistic-regression) for the update equation.

## Work out how hard the penalties shrink the fit

**`ftrl` applies fixed-mass penalties while data evidence scales with row weights and arrival density.** Denser or heavier streams overcome the penalties faster, whereas shorter half-lives shrink coefficients more strongly. With unit weights and one row per clock unit, steady-state regularization equals a mean-scale ridge of `(1 − f)(beta/alpha + l2)`, where `f` is one-row decay (`0.5 ** (1 / half_life)`).

1. **Compute the effective mean-scale ridge `(1 − f)(beta/alpha + l2)`.** At the defaults (`beta/alpha + l2 = 11`), `half_life=100` produces an effective ridge of `0.076`.
2. **Check the shrinkage factor `1 / (1 + r)` on the intercept.** Because the intercept multiplies the constant `1`, a constant target of `5` under `loss="squared"` shrinks to `4.65` at `half_life=100` and `4.96` at `1000`.
3. **Reduce `beta` and `l2`, or lengthen `half_life`, to lighten shrinkage.** Setting `beta=0.1, l2=0` cuts `beta/alpha + l2` from `11` down to `1`. A longer half-life reduces `1 − f`, and higher row weights or denser arrivals outweigh fixed penalties sooner.
4. **Switch to [`lasso`](../models/regression.md#lasso--lasso-path-its-penalty-chosen-as-it-runs) when `l1` sparsity must stay invariant to row weights and density.** `lasso` applies its penalty on the normalized mean scale.

**Penalty bias hits 0/1 logistic targets hardest**, since logistic curvature is at most `0.25` and pins log-odds weakly. Across 50 seeds of a two-feature logistic stream at `half_life=200` (one row per clock unit), default penalties sat up to `0.41` away from decayed maximum likelihood in at least one coefficient. Switching to `beta=0.1, l2=0` cut that gap to `0.17`.

Fit a constant target of `5` beside noise feature `x` across two half-lives and two penalty levels, comparing every fitted intercept against `5 / (1 + r)`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Generate a constant target of 5 alongside a pure-noise feature x.
n = 20_000
x = np.random.default_rng(1).standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": np.full(n, 5.0)}).write_parquet("five.parquet")

# Compare default (`beta=1`, `l2=1`) vs. light (`beta=0.1`, `l2=0`) penalties at two half-lives.
settings = {"default": dict(beta=1.0, l2=1.0), "light": dict(beta=0.1, l2=0.0)}
specs = [
    rp.spec.ftrl(f"{name}_{hl:g}", targets=["y"], features=["x"], loss="squared", clock="t", gap_cap=10.0,
                 half_life=hl, alpha=0.1, **kw)
    for hl in (100.0, 1_000.0) for name, kw in settings.items()
]
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("five.parquet"))

# Compare each fitted intercept against the steady-state ridge prediction 5 / (1 + r).
intercepts = dict(bank.coef().filter(term="intercept").select("spec", "coef").iter_rows())
for hl in (100.0, 1_000.0):
    for name, kw in settings.items():
        r = (1 - 0.5 ** (1 / hl)) * (kw["beta"] / 0.1 + kw["l2"])     # effective mean-scale ridge
        print(f"half_life {hl:>4g}, {name:>7}: fitted {intercepts[f'{name}_{hl:g}']:.3f}, "
              f"5 / (1 + {r:.4f}) = {5 / (1 + r):.3f} (planted 5)")
```

```text
half_life  100, default: fitted 4.648, 5 / (1 + 0.0760) = 4.647 (planted 5)
half_life  100,   light: fitted 4.963, 5 / (1 + 0.0069) = 4.966 (planted 5)
half_life 1000, default: fitted 4.962, 5 / (1 + 0.0076) = 4.962 (planted 5)
half_life 1000,   light: fitted 4.995, 5 / (1 + 0.0007) = 4.997 (planted 5)
```

With default penalties at `half_life=100`, shrinkage pulls the intercept 7% below `5`. Either lightening the penalties or lengthening the half-life tenfold brings it within 1%.

## Put the penalties in each feature's units of spread

**Without `standardize`, `l1` evaluates raw feature units, zeroing small-scale predictive features while letting large-scale noise clear the threshold.** Setting `standardize=True` runs each FTRL step on running-standardized features so `l1`, `l2`, `alpha`, and `beta` act uniformly in units of feature spread. Reported `coef` values are automatically converted back to raw feature units. `standardize` defaults to `False` to preserve rheon 2.0.0 outputs bit for bit.

1. **Enable `standardize=True` whenever feature scales differ** or are unknown ahead of time.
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
as_they_stand: kept ['x3', 'x4', 'x5', 'x6', 'x7', 'x8', 'x9']; classed right 0.50
 standardized: kept ['x0', 'x1', 'x2']; classed right 0.78
```

Unstandardized `l1` drops all three active features and keeps all seven noise columns, reducing accuracy to a coin flip (`0.50`). Enabling `standardize=True` recovers the exact three true features (`0.78` accuracy).

## Key parameters

Control `ftrl`'s learning scale, L1 sparsity, L2 shrinkage, loss, and feature scaling with these parameters:

| parameter | default | effect |
|---|---|---|
| `alpha` | `0.1` | Per-coordinate learning-rate scale; larger values lower the effective ridge `(1 − f)(beta/alpha + l2)` and move weights faster. |
| `beta` | `1.0` | Smoothing constant stabilizing early gradient steps; contributes `beta / alpha` (`10` at defaults) to fixed-mass regularization. |
| `l1` | `0.0` | L1 sparsity threshold zeroing slopes whose summed gradient stays below `l1`. |
| `l2` | `1.0` | Fixed-mass L2 ridge penalty added on top of `beta / alpha`. |
| `loss` | `"logistic"` | Objective function: `"logistic"` for 0/1 probabilities or `"squared"` for continuous targets. |
| `standardize` | `False` | Scales features by their running spread before applying `l1`, `l2`, `alpha`, and `beta`; reported `coef` converts back to original units. |

## Check the result

**Compare your `ftrl` fit against an unpenalized reference on identical rows.** On a known level, verify the fitted intercept matches `1 / (1 + r)` of the true mean. On real squared-loss streams, run [`ewridge`](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) with `ridge=0` and the same half-life alongside `ftrl` to see how hard the penalties pull each coefficient. See [Choose a learning rate](choose-a-learning-rate.md#choose-ftrls-alpha) for tuning `alpha`, which moves the same effective ridge.

| what you see | what it means | what to do |
|---|---|---|
| intercept or slopes shrink far below truth at short `half_life` | fixed-mass `beta/alpha + l2` dominates the decayed weight | lower `beta` and `l2` (such as `beta=0.1, l2=0.0`) or lengthen `half_life` |
| `l1` drops predictive small-scale columns and keeps large-scale noise | unstandardized `l1` evaluates gradients in raw feature units | set `standardize=True` and re-tune `l1` on unit-spread features |
| feature sparsity changes when row weights or arrival density change | `ftrl` penalties sit on fixed sum scale rather than normalized mean scale | rescale `l1`/`l2` with arrival rate, or switch to `lasso` |
| logistic accuracy stalls near 50% despite informative features | `l1` threshold exceeds the logistic gradient mass (`<= 0.25` curvature) | lower `l1` and verify `strict_binary=True` catches non-0/1 target rows |

Switch to [`lasso`](../models/regression.md#lasso--lasso-path-its-penalty-chosen-as-it-runs) when you need continuous-target L1 selection invariant to arrival density ([Choose columns on the lasso path](choose-columns-on-the-lasso-path.md)), or to [`glm`](../models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) for count and positive-target distributions beyond binary logistic.

## Next steps

Extend this workflow with these related guides and references:

- [Choose a learning rate](choose-a-learning-rate.md#choose-ftrls-alpha) — tune `ftrl`'s `alpha` alongside `sgd` and `pa` step sizes.
- [Choose columns on the lasso path](choose-columns-on-the-lasso-path.md) — run mean-scale sparse selection online with `lasso`.
- [`ftrl` reference](../models/regression.md#ftrl--online-logistic-regression) — update equations, logistic vs. squared loss, and `strict_binary`.
- [Output fields for `ftrl`](../OUTPUTS.md#ftrl) — exact output field names and dtypes.
