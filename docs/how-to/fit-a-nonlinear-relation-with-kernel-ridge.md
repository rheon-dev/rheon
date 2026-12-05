<!-- kind: how-to -->
# Fit a nonlinear relation with kernel ridge

This how-to is for anyone whose target depends on a few features through
curves and interactions that a linear model leaves in its residuals. Where
you do not know the shape well enough to build spline columns, it fits
`krls`, an online kernel ridge regression, chooses its kernel's length
scale, and keeps the fit current when the relation moves.

## Prerequisites

These steps need the library and a few numeric features:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- A target and a handful of features, one row an observation in
  [clock](../GLOSSARY.md#time) order. A kernel compares rows by their
  distance in the features, so the features need comparable units: divide
  each by its standard deviation first where they differ.
- The parameters of
  [`rp.spec.krls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.krls),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#krls--online-kernel-regression) gives the
  equations it solves at each row.

## Fit the relation and choose the length scale

`krls` keeps a dictionary of up to `max_atoms` rows that span the feature
space, admitted one at a time by approximate linear dependence, and solves
kernel ridge regression on them. Each row is predicted before it is
learned.

1. **Name the target in `targets` and the features in `features`.**
2. **Keep `kernel="rbf"`**, the Gaussian kernel `exp(-gamma ||x - y||²)`,
   unless you have a reason for `"laplacian"`, `"poly"` or `"linear"`.
3. **Set `gamma` to about `1 / (number of features × each feature's
   variance)`.** The default, `1 / len(features)`, presumes features of
   variance 1. A `gamma` far too small makes every row look alike and fits
   little more than the mean. One far too large makes every row a stranger,
   fills the dictionary, and fits noise.
4. **Leave `max_atoms` at 100 unless the fit is short of atoms.** Give
   `emit_n_atoms=True` and read `n_atoms`: a dictionary that sits at
   `max_atoms` may need more. Each atom costs state, and a spec whose
   state would pass `max_state_bytes` (256 KB by default) is refused when
   it is built, with the largest `max_atoms` that fits.
5. **Give `ridge`**, scikit-learn's `alpha`, larger where the target is
   noisy. The default is 1.0.

This code draws a surface `sin(2 x0) + 0.5 x1²` in two features with
variance 4/3, and fits it with a linear model and with `krls` at three
settings:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 10,000 rows of a curved surface in two features, plus noise of standard deviation 0.2.
rng = np.random.default_rng(21)
n = 10_000
x0 = rng.uniform(-2, 2, n)
x1 = rng.uniform(-2, 2, n)
truth = np.sin(2 * x0) + 0.5 * x1 ** 2
pl.DataFrame({"x0": x0, "x1": x1, "y": truth + rng.normal(0, 0.2, n), "truth": truth}).write_parquet("surface.parquet")

# 1 to 4. A linear fit, krls at its defaults (gamma 0.5), at too few atoms, and at a gamma 100 times too large.
specs = [
    rp.spec.ewridge("linear", targets=["y"], features=["x0", "x1"], half_life=float("inf")),
    rp.spec.krls("kernel", targets=["y"], features=["x0", "x1"], emit_n_atoms=True),
    rp.spec.krls("few_atoms", targets=["y"], features=["x0", "x1"], max_atoms=20, emit_n_atoms=True),
    rp.spec.krls("gamma_50", targets=["y"], features=["x0", "x1"], gamma=50.0, emit_n_atoms=True),
]
out = pl.scan_parquet("surface.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# Each fit's error against the true surface on the second half, and the atoms it used.
late = out.filter(pl.col("row") >= 5_000)
for s in ("linear", "kernel", "few_atoms", "gamma_50"):
    rmse = ((late[s].struct.field("pred_y") - late["truth"]) ** 2).mean() ** 0.5
    atoms = late[s].struct.field("n_atoms").max() if s != "linear" else "-"
    print(f"{s}: error {rmse:.3f}, atoms {atoms}")
```

```text
linear: error 0.861, atoms -
kernel: error 0.022, atoms 55
few_atoms: error 0.094, atoms 20
gamma_50: error 0.672, atoms 100
```

At its defaults `krls` lands within 0.02 of the true surface with 55 of
its 100 atoms, where the linear fit misses by 0.86. Twenty atoms are too
few to span the surface. At `gamma=50` nearly every row is an atom, so
the dictionary fills early, and the fit cannot reach the rest of the
space.

## Keep the fit current when the relation moves

Without a decay or a window, every row ever learned counts alike, and a
relation that changes is followed only as new rows outweigh old ones.

1. **Give `half_life`** to weigh rows by their decay. The dictionary
   stays, and its coefficients follow the newer rows. This is the cheaper
   choice: the state is set by `max_atoms`, not by the rows.
2. **Or give `window_rows` or `window_size`** for an exact kernel ridge
   regression on the rows in the window, as scikit-learn's `KernelRidge`
   fits them. Each row in the window is held with a factor that grows with
   the square of the rows, so the default `max_state_bytes` allows a window
   of 250 rows with two features. A window refuses `half_life`,
   `max_atoms` and `ald_threshold`.

This code flips the sign of the `sin(2 x0)` term halfway through, and
fits every row, a half-life of 500 rows and a window of 250 rows:

```python
# The same features; the sin term changes sign after row 5,000.
rng = np.random.default_rng(22)
truth2 = np.where(np.arange(n) < n // 2, np.sin(2 * x0), -np.sin(2 * x0)) + 0.5 * x1 ** 2
pl.DataFrame({"x0": x0, "x1": x1, "y": truth2 + rng.normal(0, 0.2, n), "truth": truth2}).write_parquet("flip.parquet")

# 1 and 2. Every row, a half-life of 500 rows, and a window of the last 250 rows.
specs = [
    rp.spec.krls("every_row", targets=["y"], features=["x0", "x1"]),
    rp.spec.krls("half_life", targets=["y"], features=["x0", "x1"], half_life=500),
    rp.spec.krls("window", targets=["y"], features=["x0", "x1"], window_rows=250),
]
o = pl.scan_parquet("flip.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# Each fit's error against the true surface, before the flip and well after it.
for s in ("every_row", "half_life", "window"):
    e = o[s].struct.field("pred_y") - o["truth"]
    before = (e.filter(o["row"].is_between(4_000, 4_999)) ** 2).mean() ** 0.5
    after = (e.filter(o["row"] >= 7_000) ** 2).mean() ** 0.5
    print(f"{s}: rows 4,000 to 4,999 {before:.3f}, rows from 7,000 {after:.3f}")
```

```text
every_row: rows 4,000 to 4,999 0.032, rows from 7,000 0.790
half_life: rows 4,000 to 4,999 0.086, rows from 7,000 0.086
window: rows 4,000 to 4,999 0.171, rows from 7,000 0.162
```

The fit of every row is still averaging the two relations 2,000 rows
after the flip. The half-life follows it, and the window of 250 rows does
too, with a noisier fit from fewer rows.

## Check the result

**Compare `resid_<t>` with a linear model's on the same rows**, as the
first example does with the true surface. Where `krls` helps, its
residuals fall toward the noise. Then read `n_atoms` against `max_atoms`.

| what you see | what it means | what to do |
|---|---|---|
| a fit no better than the mean, `n_atoms` at 1 | `gamma` is far too small for the features' spread | give a larger `gamma`, or divide the features by their standard deviations |
| `n_atoms` at `max_atoms` within the first rows, and a poor fit | `gamma` is far too large | lower `gamma` toward `1 / (features × variance)` |
| `n_atoms` at `max_atoms` and the fit still improving with more | the dictionary is too small for the space | give a larger `max_atoms`, and a larger `max_state_bytes` if the spec is refused |
| an error that a group's state would pass `max_state_bytes` | `max_atoms` or `window_rows` too large for the cap | take the largest value the error names, or give a larger `max_state_bytes` |
| a fit that does not follow a change | every row counts alike | give `half_life`, or a window |
| an error that `coef_every` or `emit_se_coef` is refused | `krls` has no coefficient for each feature | read the predictions; for coefficients, use spline columns and a linear model |

Every parameter, among them `kernel`, `ald_threshold` and `closed`, is in
`krls`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.krls),
and each field in [OUTPUTS.md](../OUTPUTS.md#krls). Where you know the
shape in one feature, spline columns in a linear model, as [Fit a curve
with splines](fit-a-curve-with-splines.md) shows, keep a coefficient for
each part of the curve.
