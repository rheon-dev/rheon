<!-- kind: how-to -->
# Choose `ftrl`'s penalties

This how-to is for anyone who fits `ftrl`, the logistic or sparse linear
regression that takes one gradient step a row, and finds its fit shrunk
toward zero, or zeroing the wrong features. It works out how hard the
penalties `beta`, `l1` and `l2` shrink the fit under a half-life, how to
shrink it less, and how to make `l1` judge every feature in the same
units with `standardize=True`.

## Prerequisites

These steps need the library:

- rheon installed with Polars, with numpy for the recipe, which builds its own
  data and saves it to a parquet file.
- Optionally a [clock](../GLOSSARY.md#time) column, with the `gap_cap` a
  clock requires. Without one, each row is one clock unit. The recipe's
  clock `t` steps by 1 a row, the same as no clock.
- The parameters of
  [`rheon.spec.ftrl`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ftrl),
  which its docstring defines: `alpha`, the learning-rate scale (0.1 by
  default), `beta`, its smoothing (1.0), `l1`, the L1 penalty (0.0), and
  `l2`, the L2 penalty (1.0). Its entry in
  [MODELS.md](../MODELS.md#ftrl--online-logistic-regression) gives its
  update equation.

## Work out how hard the penalties shrink the fit

**`ftrl`'s penalties keep a fixed mass, while the evidence grows with the
weights and the rows' density.** So a heavier or denser stream overcomes
them sooner, and a shorter half-life shrinks the fit more. With unit
weights and rows one clock unit apart, the penalties act in steady state as
a ridge of `(1 − f)(beta/alpha + l2)` on the mean scale. Here `f` is the
decay factor over one row's clock, `0.5 ** (1 / half_life)` for rows one
clock unit apart.

1. **Compute the ridge `(1 − f)(beta/alpha + l2)`.** At the defaults,
   `beta/alpha + l2` is 11, so at `half_life=100` the ridge is 0.076.
2. **Read what it does to the intercept.** A ridge `r` on the mean scale
   shrinks the intercept, whose feature is the constant 1, by a factor
   `1 / (1 + r)`. Under `loss="squared"`, a constant target of 5 is then
   fitted at 4.65 at `half_life=100`, and at 4.96 at 1000.
3. **To shrink less, lower `beta` and `l2`, or lengthen the half-life.**
   `beta=0.1, l2=0` makes `beta/alpha + l2` 1, an eleventh of the
   default's. A longer half-life makes `1 − f` smaller. Rows of a larger
   weight, or more rows a clock unit, outweigh the same penalties sooner.
4. **To keep `l1` zeroing the same coefficients whatever the weights and
   the rows' density, use
   [`lasso`](../MODELS.md#lasso--lasso-path-its-penalty-chosen-as-it-runs)
   instead.** Its penalty is on the mean scale.

**The ridge weighs most on a 0/1 target,** whose log-odds the evidence
pins only weakly: a probability's curvature is at most a quarter. On two
features at `half_life=200`, with one row a clock unit, the defaults left
the logistic fit at its steady state up to 0.41 from the decayed maximum
likelihood in some coefficient, the worst of 50 seeds. `beta=0.1, l2=0`
left it 0.17 from it. So on a 0/1 target, lower `beta` and `l2` as step
3 does.

The recipe plants a constant target of 5 beside a feature `x` that is
noise. It prints each spec's fitted intercept beside `5 / (1 + r)`, the
ridge's prediction, at two half-lives, at the default penalties and at
`beta=0.1, l2=0`. This code builds its own data:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# A constant target of 5, and a feature x that is noise.
n = 20_000
x = np.random.default_rng(1).standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": np.full(n, 5.0)}).write_parquet("five.parquet")

# ftrl under the squared loss, at two half-lives, with the default penalties and lighter ones.
settings = {"default": dict(beta=1.0, l2=1.0), "light": dict(beta=0.1, l2=0.0)}
specs = [
    rp.spec.ftrl(f"{name}_{hl:g}", targets=["y"], features=["x"], loss="squared", clock="t", gap_cap=10.0,
                 half_life=hl, alpha=0.1, **kw)
    for hl in (100.0, 1_000.0) for name, kw in settings.items()
]
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("five.parquet"))

# Each fitted intercept, beside the ridge's prediction and the planted 5.
intercepts = dict(bank.coef().filter(term="intercept").select("spec", "coef").iter_rows())
for hl in (100.0, 1_000.0):
    for name, kw in settings.items():
        r = (1 - 0.5 ** (1 / hl)) * (kw["beta"] / 0.1 + kw["l2"])     # the ridge on the mean scale
        print(f"half_life {hl:>4g}, {name:>7}: fitted {intercepts[f'{name}_{hl:g}']:.3f}, "
              f"5 / (1 + {r:.4f}) = {5 / (1 + r):.3f} (planted 5)")
```

```text
half_life  100, default: fitted 4.648, 5 / (1 + 0.0760) = 4.647 (planted 5)
half_life  100,   light: fitted 4.963, 5 / (1 + 0.0069) = 4.966 (planted 5)
half_life 1000, default: fitted 4.962, 5 / (1 + 0.0076) = 4.962 (planted 5)
half_life 1000,   light: fitted 4.995, 5 / (1 + 0.0007) = 4.997 (planted 5)
```

At the default penalties and a half-life of 100 rows, the fit stands 7%
below the planted 5. Lighter penalties, or a half-life ten times longer,
bring it within 1%.

## Put the penalties in each feature's units of spread

**Without `standardize`, `l1` judges each coefficient in its feature's
own units, so it zeroes a feature measured in thousandths that one
measured in thousands would clear with noise alone.** `standardize=True`
runs the update on each feature divided by its running standard
deviation, so `l1`, `l2`, `alpha` and `beta` act on every feature in units
of its spread. `coef` is still reported in the features' own units. The
default is `False`, the update of rheon 2.0.0, so that no earlier output
moves.

1. **Set `standardize=True` when the features' scales differ,** or when
   you do not know them in advance.
2. **Choose `l1` once, for features of spread 1.** It then zeroes a
   coefficient by its evidence, whatever the feature's units.

The recipe plants a 0/1 target that depends on three features measured in
thousandths, beside seven of noise measured in thousands. This code
builds its own data:

```python
# A 0/1 target moved by x0 to x2, in thousandths, beside x3 to x9, noise in thousands.
rng = np.random.default_rng(8)
n, k = 20_000, 10
z = rng.standard_normal((n, k))
logit = z[:, :3] @ np.array([1.5, -1.0, 1.0])
up = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(float)
names = [f"x{i}" for i in range(k)]
pl.DataFrame(z * np.array([1e-3] * 3 + [1e3] * 7), schema=names).with_columns(up=up).write_parquet("units.parquet")

# The same ftrl and l1, on the features as they stand and standardized.
specs = [
    rp.spec.ftrl(name, targets=["up"], features=names, half_life=float("inf"), l1=300.0,
                 standardize=standardize, strict_binary=True)
    for name, standardize in (("as_they_stand", False), ("standardized", True))
]
bank = rp.ModelBank(specs)
out = pl.concat(bank.fit_predict_batches(pl.scan_parquet("units.parquet")))

# The features each fit kept, and how often it classed the second half's rows right, out-of-sample.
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

On the features as they stand, `l1` zeroed the three that move the
probability and kept the seven of noise, so the fit classes no better
than a coin. Standardized, it kept exactly the three.

## Check the result

**Compare the fit with an unpenalized one on the same rows.** On a target
whose level you know, as in the recipe, the fitted intercept should
stand near `1 / (1 + r)` of it. On your own stream under
`loss="squared"`, fit the same features with
[`ewridge`](../MODELS.md#ewridge--exponentially-weighted-ridge-regression)
at `ridge=0` and the same half-life, and read how far `ftrl`'s
coefficients stand from its. [Choose a learning rate](choose-a-learning-rate.md#choose-ftrls-alpha)
sets `alpha`, which moves the same ridge.
