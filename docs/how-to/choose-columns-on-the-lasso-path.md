<!-- kind: how-to -->
# Choose columns on the lasso path

Select sparse feature subsets either online with `lasso` or offline from saved Grams with `rheon.gram`. On the stream, configure `penalties`, online penalty ranking (`select_half_life`), iteration limits (`max_iter`), and non-negative slopes (`positive`). Offline on a [Gram](../GLOSSARY.md#fitting-a-model), trace exact entry knots (penalties where the active column set changes) with `rheon.gram.lars_path`, and pick a penalty by held-out error with `rheon.gram.lasso_path`.

## Prerequisites

Prepare the following before running sparse selection:

- rheon installed with Polars and NumPy (`pip install "rheon[polars,numpy]"`), as each script writes its own synthetic Parquet file.
- For streaming selection, the parameters in [`rheon.spec.lasso`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.lasso) and the update equation in [MODELS.md](../models/regression.md#lasso--lasso-path-its-penalty-chosen-as-it-runs).
- For Gram-based paths, one Gram per block from a single streaming pass ([Keep a Gram per block in one pass](fit-weekly-grams-in-one-pass.md)). See [Choosing columns on the lasso path](../GRAM.md#choosing-columns-on-the-lasso-path) for path theory, knot behavior, and stopping rules.

## Scale the penalties with the target

`lasso` maintains the same [Gram](../GLOSSARY.md#fitting-a-model) as `ewridge` and solves coordinate descent along `penalties` on a schedule. Each penalty defines a [grid point](../GLOSSARY.md#grids) with its own prediction, and `penalty_selected_<t>` records whichever penalty held the lowest exponentially weighted [out-of-sample](../GLOSSARY.md#fitting-a-model) squared error before that row.

**Scale `penalties` proportionally with target units.** For each penalty `l`, `l` times `l1_ratio` (`1` by default) acts as an L1 threshold measured in target units. Multiplying a target by 10 therefore requires multiplying every pure-lasso penalty by 10 to select the exact same columns.

1. **List `penalties` in strictly decreasing order**, finite and non-negative, in the target's units. Keep the list concise because every solve runs one coordinate descent per penalty. Under a `window_size` that holds about as many rows as there are features, include a large penalty: at one near 0 the fit is least squares with hardly a row to spare, whose errors have almost no bound.
2. **Rescale penalties whenever target units change.** Measuring a target in cents instead of dollars requires penalties 100 times larger.
3. **Read `penalty_selected_<t>` per row** for the active penalty and `bank.coef()` for coefficients across the full path.

Simulate 10 features (only `x0`, `x1`, and `x2` active) and compare identical versus 10×-scaled penalties on `y` and `10·y`:

<details>
<summary>Generate synthetic input data (<code>sparse.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 10 features where only x0, x1, and x2 drive y; y10 equals 10 * y.
rng = np.random.default_rng(3)
n, k = 5_000, 10
x = rng.standard_normal((n, k))
y = 2.0 * x[:, 0] - 1.5 * x[:, 1] + 1.0 * x[:, 2] + rng.standard_normal(n)
names = [f"x{i}" for i in range(k)]
pl.DataFrame(x, schema=names).with_columns(y=y, y10=10 * y).write_parquet("sparse.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Fit y and y10 with identical penalties, plus y10 with 10x-scaled penalties.
penalties = [0.3, 0.1, 0.03]
common = dict(features=names, half_life=float("inf"))
specs = [
    rp.spec.lasso("fit_y", targets=["y"], penalties=penalties, **common),
    rp.spec.lasso("same_on_y10", targets=["y10"], penalties=penalties, **common),
    rp.spec.lasso("scaled_on_y10", targets=["y10"], penalties=[10 * p for p in penalties], **common),
]
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("sparse.parquet"))

# List the nonzero features retained by each spec at every penalty.
kept = (bank.coef().filter(pl.col("term") != "intercept", pl.col("coef") != 0.0)
        .group_by("spec", "penalty", maintain_order=True).agg(pl.col("term")))
print("planted: x0, x1, x2")
for spec, penalty, terms in kept.iter_rows():
    print(f"{spec:>13} at {penalty:<4g}: keeps {', '.join(terms)}")
```

```text
planted: x0, x1, x2
        fit_y at 0.3 : keeps x0, x1, x2
        fit_y at 0.1 : keeps x0, x1, x2
        fit_y at 0.03: keeps x0, x1, x2
  same_on_y10 at 0.3 : keeps x0, x1, x2
  same_on_y10 at 0.1 : keeps x0, x1, x2, x4, x6, x7, x9
  same_on_y10 at 0.03: keeps x0, x1, x2, x3, x4, x5, x6, x7, x9
scaled_on_y10 at 3   : keeps x0, x1, x2
scaled_on_y10 at 1   : keeps x0, x1, x2
scaled_on_y10 at 0.3 : keeps x0, x1, x2
```

Unscaled penalties admit noise columns on `10·y` at `0.1` and `0.03`, whereas 10×-scaled penalties recover the exact three planted columns across every grid point.

## Rank the penalties on every error so far

**Set `select_half_life=float("inf")` to rank penalties by the cumulative weighted mean of every out-of-sample squared error so far.** Under a hard window, that mean spans only rows inside the hard window. By default, penalty scores decay at the model's `half_life`.

1. **Keep the default when the optimal sparsity level shifts over time**, letting penalty selection adapt at the fit's own decay pace.
2. **Set `select_half_life=float("inf")` when sparsity is stationary** so every historical error counts toward selection (reusing `penalties` and `common` from the snippet just before):

```python
steady = rp.spec.lasso("steady", targets=["y"], penalties=penalties, select_half_life=float("inf"), **common)
```

## Give a larger `max_iter` when a descent runs out

Each solve stops after `max_iter` coordinate-descent passes (`100` by default) or once every coefficient moves by less than `tol` (`1e-10` by default) times the target's spread. If the largest standardized feature-target covariance exceeds that spread, `tol` scales against that covariance instead. Hitting the iteration cap leaves that penalty short of the true lasso optimum.

**Drop a repeated feature, or increase `max_iter`, whenever `bank.solve_failures()` reports non-convergent descents.** Correlated features slow coordinate descent, so a solve also steps straight to the minimum over its nonzero slopes wherever that costs less than sweeping on. One pair of features whose correlation is within about `1e-8` of 1 turns that step off for the whole solve, so slopes on other correlated features can stop short of their optimum too. See *Coordinate-descent convergence* in `rheon.spec.lasso`'s Notes.

1. **Check `bank.solve_failures()` after fitting.** For `lasso`, it counts every per-target, per-penalty descent that hit `max_iter`. It skips initial warm-up descents while the fit's Kish effective row count grows toward roughly `2.3` rows per feature at the default `max_iter` (see `ModelBank.solve_failures`). Under short decay or a `window_size` whose effective rows stay below that floor after aging, every hit is counted.
2. **Drop one of two features that repeat each other and refit.** More sweeps help little there. Otherwise, increase `max_iter` until `bank.solve_failures()` returns `0`.

Make `x1` repeat `x0` to about five digits and check failure counts at two `max_iter` settings and with `x1` dropped, reusing `x`, `rng`, `n`, `names`, `penalties`, and `common`:

```python
# Make x1 repeat x0 to about five digits.
x[:, 1] = x[:, 0] + 1e-5 * rng.standard_normal(n)
y = 2.0 * x[:, 0] - 1.5 * x[:, 2] + 1.0 * x[:, 3] + rng.standard_normal(n)
pl.DataFrame(x, schema=names).with_columns(y=y).write_parquet("repeats.parquet")

# Compare solve failure counts at two max_iter limits, and without x1.
specs = [rp.spec.lasso(f"max_iter_{m}", targets=["y"], penalties=penalties, max_iter=m, **common)
         for m in (100, 1_000)]
kept = common | {"features": [c for c in names if c != "x1"]}
specs.append(rp.spec.lasso("without_x1", targets=["y"], penalties=penalties, **kept))
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("repeats.parquet"))
for spec, failures in bank.solve_failures().select("spec", "solve_failures").iter_rows():
    print(f"{spec:>13}: {failures} descents ran out of sweeps")
```

```text
 max_iter_100: 13386 descents ran out of sweeps
max_iter_1000: 13415 descents ran out of sweeps
   without_x1: 0 descents ran out of sweeps
```

Ten times the sweeps leave as many descents short, while dropping the repeated feature lets every solve reach tolerance.

## Keep every slope at or above 0

**Set `positive=True` whenever negative slopes are invalid, such as long-only portfolio weights.** Coordinate descent constrains every slope to be non-negative while keeping the intercept free, matching scikit-learn's `Lasso(positive=True)`. At small penalties, this prevents noise features from taking tiny negative weights.

1. **Add `positive=True` alongside `penalties`.** Online penalty selection continues identically.
2. **Inspect `bank.coef()`** to confirm every slope at every penalty is non-negative.

Track a long-only index (`0.6·f0 + 0.4·f1`) using five funds where `f2` closely tracks `f0`:

```python
# Simulate five funds where the index equals 0.6 * f0 + 0.4 * f1 and f2 closely tracks f0.
rng = np.random.default_rng(13)
n = 2_000
f = rng.standard_normal((n, 5))
f[:, 2] = f[:, 0] + 0.3 * rng.standard_normal(n)
index = 0.6 * f[:, 0] + 0.4 * f[:, 1] + 0.5 * rng.standard_normal(n)
funds = [f"f{i}" for i in range(5)]
pl.DataFrame(f, schema=funds).with_columns(index=index).write_parquet("funds.parquet")

# 1. Fit unconstrained vs. non-negative lasso across three penalties.
common = dict(targets=["index"], features=funds, half_life=500.0, penalties=[0.03, 0.01, 0.003])
bank = rp.ModelBank([rp.spec.lasso("signed", **common), rp.spec.lasso("positive", positive=True, **common)])
bank.fit(pl.scan_parquet("funds.parquet"))

# 2. Print nonzero fund weights at each penalty.
weights = bank.coef().filter(pl.col("term") != "intercept")
for (spec, penalty), rows in weights.group_by("spec", "penalty", maintain_order=True):
    held = ", ".join(f"{t} {c:.3f}" for t, c in rows.select("term", "coef").iter_rows() if c != 0.0)
    print(f"{spec:>8} at {penalty:<5g}: {held}")
```

```text
  signed at 0.03 : f0 0.581, f1 0.350
  signed at 0.01 : f0 0.601, f1 0.370
  signed at 0.003: f0 0.608, f1 0.377, f3 -0.005, f4 -0.003
positive at 0.03 : f0 0.581, f1 0.350
positive at 0.01 : f0 0.601, f1 0.370
positive at 0.003: f0 0.608, f1 0.377
```

At `0.003`, unconstrained lasso shorts noise funds `f3` and `f4`, whereas `positive=True` keeps only `f0` and `f1`.

## Choose columns on a Gram's lasso path

Offline from saved block Grams, `rheon.gram` offers two complementary path solvers for choosing columns across arbitrary week splits:

| aspect | `rheon.gram.lars_path` (and `rheon.gram.lars_paths` for many Grams) | `rheon.gram.lasso_path` |
|---|---|---|
| algorithm | exact knot-by-knot least angle regression from the largest penalty down | warm-started coordinate descent on a user-supplied penalty grid |
| stopping rule | stops after `max_iter` knots past the first, or at the first knot with at least `max_active` active columns | finishes the last penalty in the grid |
| runtime | 4 ms for all 201 knots at 200 columns; [`rheon.gram.lars_path`](https://rheon-dev.github.io/rheon/gram.html#rheon.gram.lars_path) reports 0.2 ms for 40 knots at 200 columns and 3 ms at 2,000 | 3 to 8 ms for 25 penalties at 200 columns |
| options | positive `penalty_weights=` scaling each column's penalty | `penalty_weights=` (weight `0` pins a column in) and elastic net (`l1_ratio < 1`) |
| best for | entry order and [stability selection](select-columns-stably-over-weeks.md) | tuning by held-out error, elastic nets, or pinned unpenalized columns |

Timings were measured on 14 cores at a 1-minute load average near 12.

1. **Pool fitting and held-out block Grams with `rheon.gram.merge`.**
2. **Trace exact entry knots with `rheon.gram.lars_path(train, max_active=8)`.** It returns `penalties`, `active` column lists, and `coef` (intercept leading) at every knot.
3. **Inspect entry order.** The earliest columns to enter carry the strongest association with the target.
4. **Fit a penalty grid via `rheon.gram.lasso_path(train, grid)`**, spanning downward from the first knot by a factor of 1,000.
5. **Evaluate every grid solution on the held-out Gram** from its stored moments alone.
6. **Keep the penalty minimizing held-out MSE.**

Simulate 40 weeks of 200 correlated features (40 five-feature families, 6 active columns). Trace the first 8 active columns on weeks 1–4, verify coordinate descent against LARS at every knot, and tune a 25-point grid on the remaining 36 weeks:

<details>
<summary>Generate synthetic input data (<code>weeks.parquet</code>)</summary>

```python
from datetime import datetime, timedelta

import numpy as np
import polars as pl

# Simulate 40 weeks (20-minute spacing) of 200 features in 40 correlated families; 6 drive y (x25 varies weekly).
rng = np.random.default_rng(7)
n_weeks, per_week, k = 40, 504, 200
n = n_weeks * per_week
x = 0.7 * (rng.standard_normal((n, k)) + np.repeat(rng.standard_normal((n, k // 5)), 5, axis=1))
b25 = 0.15 + 0.3 * rng.standard_normal(n_weeks)
y = x[:, [0, 5, 10, 15, 20]] @ [0.5, 0.4, 0.3, 0.2, 0.1] + b25.repeat(per_week) * x[:, 25]
y += rng.standard_normal(n)
features = [f"x{j}" for j in range(k)]
# Add timestamps starting on a Monday and write the dataset to Parquet.
start = datetime(2025, 1, 6)  # Monday start
ts = pl.datetime_range(start, start + timedelta(minutes=20 * (n - 1)), "20m", eager=True)
pl.DataFrame({"ts": ts, **dict(zip(features, x.T)), "y": y}).write_parquet("weeks.parquet")
```

</details>

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Accumulate one weekly Gram per block in a single streaming pass without solving online.
lf = pl.scan_parquet("weeks.parquet").with_columns(week=pl.col("ts").dt.truncate("1w"))
spec = rp.spec.ewridge(
    "blocks", targets=["y"], features=features, group="week",
    half_life=float("inf"), solve_every=float("inf"), target_gaps="pairwise", gram_block_rows=256,
)
bank = rp.ModelBank([spec])
bank.fit(lf)  # stream all rows and keep only weekly Gram state
blocks = bank.gram("blocks")  # one Gram dict per week, chronological


# Score any coefficient vector on a Gram without re-reading raw rows (step 5).
def mean_squared_error(g, coef):
    """A fit's mean squared error over the rows behind g, from g's arrays alone."""
    b0, b = coef[0], coef[1:]
    gap = g["cross_moments"][0][0] - b0 - g["means"][1:] @ b
    spread = g["target_vars"][0] - 2 * b @ g["cross_centered"][0][1:] + b @ g["comoments"][1:, 1:] @ b
    return spread + gap**2


# 1. Pool weeks 1-4 for fitting and weeks 5-40 for held-out evaluation.
train, held_out = rp.gram.merge(blocks[:4]), rp.gram.merge(blocks[4:])
print(f"x25's coefficient: {b25[:4].mean():.2f} on average over these four weeks, {b25.mean():.3f} over all forty")

# 2 and 3. Walk exact LARS knots until 8 columns are active, then cross-check with coordinate descent.
path = rp.gram.lars_path(train, max_active=8)
active = []
for penalty, now in zip(path["penalties"], path["active"]):
    change = [f"+{c}" for c in now if c not in active] + [f"-{c}" for c in active if c not in now]
    print(f"knot at penalty {penalty:.4f}: {' '.join(change)}")
    active = now
cd = rp.gram.lasso_path(train, path["penalties"], tol=1e-12)  # verify coordinate descent at exact knots
print(f"coordinate descent at the knots, against LARS: within 1e-9: {np.abs(cd - path['coef']).max() < 1e-9}")

# 4 to 6. Solve a 25-point geometric penalty grid and score every point on the 36 held-out weeks.
grid = np.geomspace(path["penalties"][0], path["penalties"][0] / 1_000, 25)
fits = rp.gram.lasso_path(train, grid)
errors = [mean_squared_error(held_out, coef) for coef in fits]
best = int(np.argmin(errors))
print(f"the best penalty, {grid[best]:.4f}: {np.count_nonzero(fits[best][1:])} columns, held-out error {errors[best]:.4f}")
print(f"least squares on the same four weeks: held-out error {mean_squared_error(held_out, rp.gram.solve(train)):.4f}")
```

```text
x25's coefficient: 0.32 on average over these four weeks, 0.186 over all forty
knot at penalty 0.4918: +x0
knot at penalty 0.3408: +x5
knot at penalty 0.3172: +x25
knot at penalty 0.2741: +x10
knot at penalty 0.1933: +x15
knot at penalty 0.0784: +x20
knot at penalty 0.0752: +x117
knot at penalty 0.0720: +x4
coordinate descent at the knots, against LARS: within 1e-9: True
the best penalty, 0.0369: 18 columns, held-out error 1.1328
least squares on the same four weeks: held-out error 1.2265
```

All six true features enter first (`x25` enters third because its mean slope over weeks 1–4 is `0.32`, versus `0.186` across all 40 weeks). Only after them do `x117` (noise) and `x4` (correlated sibling of `x0`) enter. Coordinate descent matches LARS to within `1e-9` at every knot. Selecting `0.0369` keeps 18 columns and cuts held-out MSE from `1.2265` (unpenalized least squares) down to `1.1328`.

## Key parameters

Control sparsity, penalty selection memory, convergence, and sign constraints with these core `lasso` parameters:

| parameter | default | effect |
|---|---|---|
| `penalties` | required | Strictly decreasing non-negative penalties in target units solved along the coordinate-descent path. |
| `l1_ratio` | `1.0` | Share of L1 penalty in `[0, 1]`; `1.0` fits pure lasso and values below `1.0` fit an elastic net. |
| `select_half_life` | model's `half_life` | Decay half-life for ranking penalties by out-of-sample squared error; set `float("inf")` for stationary sparsity. |
| `max_iter` | `100` (`1,000` in `rheon.gram.lasso_path`) | Maximum coordinate-descent sweeps per solve; increase when collinear features cause non-convergence. |
| `tol` | `1e-10` | Relative stopping tolerance scaled by target spread (or largest standardized feature-target covariance). |
| `positive` | `False` | Constrains every slope to be non-negative while keeping the intercept free. |

## Check the result

**Verify `bank.solve_failures()` is `0`** for your streaming `lasso` spec so every coordinate descent reaches tolerance.

**Inspect the selected support.** Run `bank.fit_predict`, check the final row's `penalty_selected_<t>`, and filter `bank.coef()` to that `penalty` to confirm the retained features match domain expectations ([`lasso` example in MODELS.md](../models/regression.md#lasso--lasso-path-its-penalty-chosen-as-it-runs)).

**Cross-check Gram paths with `rheon.gram.lars_path` at the knots**, as shown in [Choose columns on a Gram's lasso path](#choose-columns-on-a-grams-lasso-path). LARS yields exact knot solutions that coordinate descent should match to tolerance. If a `ReadinessWarning` reports an unconverged penalty in `rheon.gram.lasso_path`, increase `max_iter` or use `rheon.gram.lars_path` directly.

| what you see | what it means | what to do |
|---|---|---|
| `bank.solve_failures()` returns a positive count | features that repeat one another, or more nonzero slopes than effective rows, kept coordinate descent going past `max_iter` sweeps | drop a repeated feature, or increase `max_iter` (such as `1_000`) and refit until failures reach `0` |
| noise features enter after rescaling the target | L1 penalties scale linearly with target units | rescale `penalties` by the same multiplier applied to the target |
| small negative weights on noise features in long-only models | unconstrained coordinate descent allows negative slopes at low penalties | set `positive=True` to keep all slopes non-negative |
| `ReadinessWarning` from `rheon.gram.lasso_path` | coordinate descent stopped before `tol` at a penalty point | increase `max_iter` or trace exact knots with `rheon.gram.lars_path` |

For single-pass sparse updates on very wide streams where maintaining a Gram is costly, switch to `ftrl` in [Choose `ftrl`'s penalties](choose-ftrl-penalties.md); for dense shrinkage that retains every feature, use `ewridge` in [Choose a ridge and a half-life](choose-a-ridge-and-half-life.md).

## Next steps

Extend this workflow with related guides and references:

- [Select columns that hold across the weeks](select-columns-stably-over-weeks.md) — score feature stability across block splits with `rheon.gram.lars_paths`.
- [Fit a ridge from a Gram](fit-a-ridge-from-a-gram.md) — solve ridge grids, inspect collinearity, and fit Huber regressions on saved Grams.
- [`lasso` in MODELS.md](../models/regression.md#lasso--lasso-path-its-penalty-chosen-as-it-runs) — coordinate-descent formulation and update rules.
- [Choosing columns on the lasso path](../GRAM.md#choosing-columns-on-the-lasso-path) — exact LARS knot behavior and Gram path reference.
