<!-- kind: how-to -->
# Choose a ridge and a half-life

Tune `ewridge`'s `ridge` penalty — alone or alongside `half_life` — using out-of-sample errors from `rp.eval.grid_search`, or let `evidence=True` pick the ridge automatically at every solve.

## Prerequisites

Prepare the following before running these recipes:

- rheon, Polars, and NumPy installed (each script writes its own synthetic Parquet file).
- A stream saved in clock order so `pl.scan_parquet` reads it lazily as a [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) (a Polars `LazyFrame`).
- An `ewridge` [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) and a [grid](../GLOSSARY.md#grids) of values to compare. See [Choose a model's settings from the stream's own errors](../CALIBRATION.md#choose-a-half-life-with-rpevalgrid_search) for how `rp.eval.grid_search` evaluates each choice on unseen stretches.

## Choose a ridge

**An explicit `ridge` uses the features' squared units, while an omitted `ridge` uses the variance-relative `ridge_factor` (default `1e-6` times each feature's variance).** Set `standardize=True` whenever one explicit penalty must transfer across feature scales. See [the `ewridge` reference](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) for the full solve equations.

1. **Pass a list of `ridge` values spaced by factors of about 3.** One [Gram](../GLOSSARY.md#fitting-a-model) solves every ridge in the list in a single pass.
2. **Add `standardize=True` when feature scales vary or may change.** Without it, scaling features up tenfold demands a hundredfold larger penalty for the same shrinkage.
3. **Call `rp.eval.grid_search` with the query and one spec per call.** Passing multiple specs together ranks them inside one shared grid. Each call returns one row per ridge (with a `ridge` column) plus a summary row for the out-of-sample choice.
4. **Deploy the rank-1 ridge on future rows.**
5. **Report the choice's out-of-sample error** from `table.filter(kind="choice")`.

This script searches `ridge` across forty weak features, comparing raw unit-scale features, tenfold-scaled features, and standardized tenfold features:

<details>
<summary>Generate synthetic input data (<code>wide.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 40 features with small true slopes, plus copies scaled up 10x.
rng = np.random.default_rng(5)
n, k = 20_000, 40
x = rng.standard_normal((n, k))
y = x @ rng.normal(0, 0.1, k) + rng.standard_normal(n)
unit, big = [f"x{j}" for j in range(k)], [f"big{j}" for j in range(k)]
pl.DataFrame({**dict(zip(unit, x.T)), **dict(zip(big, 10 * x.T)), "y": y}).write_parquet("wide.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1 and 2. Define one ridge-grid spec per scaling; each spec solves all 10 ridges from one Gram.
common = dict(targets=["y"], half_life=200.0, ridge=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0])
specs = [
    rp.spec.ewridge("unit", features=unit, **common),
    rp.spec.ewridge("tenfold", features=big, **common),
    rp.spec.ewridge("standardized", features=big, standardize=True, **common),
]
# 3 to 5. Search each spec separately and compare rank-1 MSE, out-of-sample choice MSE, and ridge=0.01 MSE.
for spec in specs:
    table = rp.eval.grid_search(pl.scan_parquet("wide.parquet"), spec)
    best = table.filter(rank=1).row(0, named=True)
    choice = table.filter(kind="choice")["mse"].item()
    least = table.filter(ridge=0.01)["mse"].item()
    print(f"{spec['name']:>12}: rank 1 ridge {best['ridge']:g}, mse {best['mse']:.4f}; choice {choice:.4f}; at ridge 0.01, {least:.4f}")
```

```text
        unit: rank 1 ridge 0.3, mse 1.0604; choice 1.0604; at ridge 0.01, 1.0710
     tenfold: rank 1 ridge 30, mse 1.0604; choice 1.0604; at ridge 0.01, 1.0725
standardized: rank 1 ridge 0.3, mse 1.0602; choice 1.0602; at ridge 0.01, 1.0710
```

Scaling features up tenfold shifts the optimal ridge by 100× (from `0.3` to `30`), while `standardize=True` holds it at `0.3`. At a half-life of 200 rows, the decayed history carries roughly 290 rows of weight — tight for forty weak slopes — so shrinking toward `0` lowers MSE.

To tune `ridge` offline on held-out weeks from saved Grams without re-reading the stream, see [Fit a ridge from a Gram](fit-a-ridge-from-a-gram.md).

## Let the fit choose its ridge

**Setting `evidence=True` selects `ridge` automatically at every solve by maximizing the marginal likelihood, matching scikit-learn's `BayesianRidge`.** It needs no penalty grid or second pass, gives identical fits across feature and target scales, and emits `pred_std_<t>` (predictive standard deviation) beside every prediction. See [`rp.spec.ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge) for the fixed-point iteration and `evidence_prior`.

1. **Set `evidence=True` and omit `ridge`.** `ewridge` refuses `ridge`, `ridge_scale="sum"`, `coef_prior`, `constraints`, and slope bounds (`coef_min`, `coef_max`, `coef_sum`) beside `evidence=True`.
2. **Run the spec over the stream.** Every `pred_<t>` uses a ridge chosen strictly from prior rows.
3. **Compute intervals directly from `pred_std_<t>`.** Under normal noise, `pred ± 1.645·pred_std` gives a 90% prediction interval.

Compare `evidence=True` on both feature scales from `wide.parquet` against the searched ridge of `0.3`:

```python
# 1. Compare the searched ridge against empirical-Bayes evidence on both feature scales.
specs = [
    rp.spec.ewridge("searched", targets=["y"], features=unit, half_life=200.0, ridge=0.3),
    rp.spec.ewridge("evidence", targets=["y"], features=unit, half_life=200.0, evidence=True),
    rp.spec.ewridge("evidence_tenfold", targets=["y"], features=big, half_life=200.0, evidence=True),
]
# 2. Fit all three specs in one streaming pass.
out = pl.scan_parquet("wide.parquet").rheon.fit_predict(specs).collect()

# 3. Compare out-of-sample MSE and empirical 90% interval coverage.
for name in ("searched", "evidence", "evidence_tenfold"):
    fit = out[name].struct.unnest().filter(pl.col("pred_y").is_not_null())
    line = f"{name:>16}: mse {(fit['resid_y'] ** 2).mean():.4f}"
    if "pred_std_y" in fit.columns:
        inside = (fit["resid_y"].abs() <= 1.645 * fit["pred_std_y"]).mean()
        line += f"; inside the 90% interval {inside:.1%}"
    print(line)
```

```text
        searched: mse 1.0627
        evidence: mse 1.0630; inside the 90% interval 90.0%
evidence_tenfold: mse 1.0630; inside the 90% interval 90.0%
```

Empirical-Bayes evidence matches the grid-searched ridge on both scales and hits exact 90% interval coverage. Prefer `rp.eval.grid_search` when tuning `half_life` jointly or optimizing a metric other than squared error.

## Choose the ridge and the half-life together

**Shorter half-lives base each solve on fewer effective rows and need stronger shrinkage, so tune `half_life` and `ridge` jointly.**

1. **Pass lists for both `half_life` and `ridge` in a single spec.** One Gram per half-life solves every ridge in the list.
2. **Pass the query and spec to `rp.eval.grid_search`.** The result includes both `half_life` and `ridge` columns for every grid point.
3. **Deploy the rank-1 pair on future rows.**
4. **Report the out-of-sample choice's error** from `table.filter(kind="choice")`.

Simulate forty slowly wandering slopes and search both parameters in one pass:

<details>
<summary>Generate synthetic input data (<code>walk.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 40 slopes following independent AR(1) walks (0.999 persistence, spread 0.1).
rng = np.random.default_rng(6)
n, k = 40_000, 40
x = rng.standard_normal((n, k))
# Generate each slope path one row at a time.
beta = np.empty((n, k))
beta[0] = rng.normal(0, 0.1, k)
step = rng.normal(0, 0.1 * np.sqrt(1 - 0.999**2), (n, k))
for i in range(1, n):
    beta[i] = 0.999 * beta[i - 1] + step[i]
# Compute the target and write the stream to Parquet for lazy scanning.
names = [f"x{j}" for j in range(k)]
y = (x * beta).sum(axis=1) + rng.standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), **dict(zip(names, x.T)), "y": y}).write_parquet("walk.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1. Define a 3 x 7 grid (21 grid points solved from 3 Grams).
spec = rp.spec.ewridge(
    "grid", targets=["y"], features=names, clock="t", gap_cap=5.0,
    half_life=[50.0, 200.0, 800.0], ridge=[0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
)
# 2. Evaluate all 21 pairs in a single pass.
table = rp.eval.grid_search(pl.scan_parquet("walk.parquet"), spec)

# 3 and 4. Print the best ridge per half-life, the rank-1 pair, and the out-of-sample choice MSE.
settings = table.filter(kind="candidate")
for half_life, ridge, mse in settings.sort("mse").group_by("half_life", maintain_order=True).first().sort("half_life").select("half_life", "ridge", "mse").iter_rows():
    print(f"half-life {half_life:>3.0f}: best ridge {ridge:g}, mse {mse:.4f}")
best = settings.filter(rank=1).row(0, named=True)
print(f"rank 1: half-life {best['half_life']:.0f}, ridge {best['ridge']:g}; chosen from earlier rows: mse {table.filter(kind='choice')['mse'].item():.4f}")
```

```text
half-life  50: best ridge 1, mse 1.2224
half-life 200: best ridge 0.3, mse 1.1662
half-life 800: best ridge 0.1, mse 1.2533
rank 1: half-life 200, ridge 0.3; chosen from earlier rows: mse 1.1662
```

As `half_life` falls from `800` to `50` rows, the optimal `ridge` climbs tenfold from `0.1` to `1`.

## Key parameters

Control penalty grids, scale invariance, automatic evidence tuning, and split evaluation with these parameters:

| parameter | default | effect |
|---|---|---|
| `ridge` (`ewridge`) | `None` (uses `ridge_factor`) | Explicit scalar or list of L2 penalties in squared feature units (or correlation units when `standardize=True`); a list solves every penalty from one Gram per `half_life`. |
| `ridge_factor` (`ewridge`) | `1e-6` | Dimensionless variance-relative penalty `ridge_factor * c_ii` applied when `ridge` is omitted with `standardize=False`, `ridge_scale="mean"`, and `evidence=False`. |
| `half_life` (`ewridge`) | required (or `lam`) | Scalar or list of decay half-lives in rows or clock units; each distinct value maintains one Gram. |
| `standardize` (`ewridge`) | `False` | Standardize features by their running spread before applying `ridge` so one penalty transfers across feature scales. |
| `evidence` (`ewridge`) | `False` | Pick `ridge` automatically at every solve by maximizing marginal likelihood (refuses explicit `ridge`, `ridge_factor`, `coef_prior`, `constraints`, and slope bounds) and emit `pred_std_<t>`. |
| `n_splits` (`grid_search`) | `5` | Contiguous time splits used by `rp.eval.grid_search` to rank candidates and evaluate the out-of-sample `"choice"` row. |
| `scoring` (`grid_search`) | `"mse"` | Selection metric (`"mse"` or `"loglik"`) used to rank grid points. |

## Check that it worked

A search succeeds when the rank-1 ridge sits strictly inside your grid and the choice MSE tracks the rank-1 MSE closely:

| what you see | what it means | what to do |
|---|---|---|
| rank-1 ridge hits the smallest or largest value in the list | the optimum may lie beyond the grid edge | extend the grid past that end and search again |
| best ridge shifts across half-lives | memory length and shrinkage interact | search `half_life` and `ridge` together in one spec |
| best ridge changes when feature scales change, as `tenfold` showed | `ridge` scales with feature variance when unstandardized | set `standardize=True`, or re-run the search on the rescaled features |

To pick or average grid points online row by row instead of fixing one setting up front, use `emit_selected=True` or `emit_averaged=True` in [Choose among a grid online](choose-among-a-grid-online.md). For heavy-tailed outliers or sparse feature selection, switch to `huber` or `lasso` ([Choose a model](choose-a-model.md)).

## Next steps

Extend this workflow with these related guides and references:

- [Choose among a grid online](choose-among-a-grid-online.md) — switch or average across grid points online on every row, or compare splits manually.
- [Fit a ridge from a Gram](fit-a-ridge-from-a-gram.md) — sweep ridge penalties offline across saved weekly Grams without re-reading raw rows.
- [`ewridge` reference](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) — exact ridge equations, `evidence` fixed-point iteration, and `ridge_scale` options.
- [Choose a half-life with `rp.eval.grid_search`](../CALIBRATION.md#choose-a-half-life-with-rpevalgrid_search) — how `grid_search` ranks grid points out-of-sample.
