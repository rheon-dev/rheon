<!-- kind: how-to -->
# Choose a changepoint hazard

Tune `bocpd`'s expected regime length (`hazard_rows`, `hazard`, or negative-binomial `hazard_kind="neg_binomial"`) and conjugate priors against out-of-sample log-likelihood via `rp.eval.grid_search`, pass a known noise variance (`obs_var`), and temper isolated outliers (`robust_beta`).

## Prerequisites

Prepare the following before tuning `bocpd`:

- rheon, Polars, and NumPy installed (each script writes its own synthetic Parquet file).
- A stream saved in clock order so `pl.scan_parquet` reads it lazily as a [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) (a Polars `LazyFrame`).
- A `bocpd` [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) ([`bocpd` in MODELS.md](../models/regimes.md#bocpd--how-long-has-this-regime-lasted)) and hazard values to compare. See [Choose a model's settings from the stream's own errors](../CALIBRATION.md) for how `rp.eval.grid_search` evaluates choices on unseen stretches.

## Choose the hazard

**Evaluate `bocpd` with `scoring="loglik"`, the out-of-sample predictive log-density on every row.** Summed across the stream, it equals the log marginal likelihood — the exact Bayesian criterion for model comparison. Because `bocpd` has no regression target, it has no squared error to evaluate (see *What is scored* in [`rp.eval.grid_search`](https://rheon-dev.github.io/rheon/eval.html#rheon.polars.eval.grid_search)).

1. **Choose row-based (`hazard_rows`) or clock-based (`hazard`) breaks.** `hazard_rows` sets expected rows per regime so irregular gaps (like weekends) count as one row. `hazard` sets expected clock time between breaks (a numeric clock span, or a duration like `hazard="1h"` on timestamps), making long gaps likely breaks. See `bocpd`'s docstring under `hazard` and *A clock hazard* for zero-step and gap rules.
2. **Wrap shared parameters in a builder using `functools.partial`.** Each hazard requires its own spec.
3. **Run `rp.eval.grid_search` with `param_grid` and `scoring="loglik"`.** Higher `loglik` per row ranks first.
4. **Deploy the rank-1 hazard** on future rows.
5. **Report the out-of-sample choice score** from `table.filter(kind="choice")`.

Simulate a series whose mean jumps every 200 rows on average (level spread `2`, noise spread `1`) and tune `hazard_rows`:

<details>
<summary>Generate synthetic input data (<code>jumps.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate regimes whose mean jumps every 200 rows on average (level spread 2, unit noise).
rng = np.random.default_rng(14)
n = 20_000
regime = np.cumsum(rng.random(n) < 1 / 200)
x = rng.normal(0, 2.0, regime.max() + 1)[regime] + rng.standard_normal(n)
pl.DataFrame({"x": x}).write_parquet("jumps.parquet")
```

</details>

```python
import functools

import polars as pl

from rheon import polars as rp

# 2. Define a bocpd builder with conjugate priors matching the planted spreads.
bocpd = functools.partial(
    rp.spec.bocpd, features=["x"], mean_prior=[0.0], covariance_prior=[1.0],
    mean_precision_prior=0.25, degrees_of_freedom_prior=2.0,   # prior mean variance 1 / 0.25 = 4
)
# 3. Score five hazard values by out-of-sample log-likelihood in one pass.
table = rp.eval.grid_search(pl.scan_parquet("jumps.parquet"), bocpd, {"hazard_rows": [20.0, 60.0, 200.0, 600.0, 2_000.0]}, scoring="loglik")

# 4 and 5. Print each hazard's score, rank, and the out-of-sample choice log-likelihood.
for hazard, loglik, rank in table.filter(kind="candidate").select("hazard_rows", "loglik", "rank").iter_rows():
    print(f"hazard {hazard:>5g}: loglik {loglik:.4f} a row, rank {rank}")
print(f"chosen from earlier rows: loglik {table.filter(kind='choice')['loglik'].item():.4f} a row")
```

```text
hazard    20: loglik -1.5035 a row, rank 5
hazard    60: loglik -1.4779 a row, rank 3
hazard   200: loglik -1.4729 a row, rank 1
hazard   600: loglik -1.4751 a row, rank 2
hazard  2000: loglik -1.4796 a row, rank 4
chosen from earlier rows: loglik -1.4731 a row
```

The planted mean regime length (`200`) ranks first.

## Give regimes a typical length

**Set `hazard_kind="neg_binomial"` when regimes cluster around a typical duration rather than breaking at a constant per-row rate.** Under `hazard_rows`, a break is equally probable at row 1 or row 200. With `"neg_binomial"`, run lengths follow a negative binomial with shape `hazard_k` and step probability `hazard_p`. Every regime lasts at least `hazard_k` rows with mean `hazard_k / hazard_p`, and larger `hazard_k` concentrates durations tightly around that mean. Setting `hazard_k=1` reduces to the constant hazard `hazard_rows = 1 / hazard_p`.

1. **Choose the target mean length (`hazard_k / hazard_p`)**, just as you pick `hazard_rows`.
2. **Create one spec per shape `hazard_k` with `hazard_p = hazard_k / mean`.** `bocpd` refuses `hazard_rows` alongside `hazard_kind="neg_binomial"`.
3. **Rank all specs with `rp.eval.grid_search(..., scoring="loglik")`** and deploy rank 1.

Simulate regimes averaging roughly 200 rows (minimum around 100) and compare constant versus negative-binomial hazards:

```python
# Simulate negative-binomial regime lengths (shape 16, mean 200) with shifting means and unit noise.
rng = np.random.default_rng(17)
runs = 16 + rng.negative_binomial(16, 16 / 200, 100)
regime = np.repeat(np.arange(len(runs)), runs)
x = rng.normal(0, 2.0, len(runs))[regime] + rng.standard_normal(len(regime))
pl.DataFrame({"x": x}).write_parquet("runs.parquet")

# 1 and 2. Compare constant hazard (k=1) against negative-binomial shapes 4, 16, and 64 at mean 200.
priors = dict(features=["x"], mean_prior=[0.0], covariance_prior=[1.0], mean_precision_prior=0.25,
              degrees_of_freedom_prior=2.0)
shapes = [rp.spec.bocpd("k_1", hazard_rows=200.0, **priors)]
shapes += [rp.spec.bocpd(f"k_{k}", hazard_kind="neg_binomial", hazard_k=k, hazard_p=k / 200, **priors) for k in (4, 16, 64)]
# 3. Score every shape by out-of-sample log-likelihood in one streaming pass.
table = rp.eval.grid_search(pl.scan_parquet("runs.parquet"), shapes, scoring="loglik")
print(f"regimes: {runs.mean():.0f} rows on average, the shortest {runs.min()}")
for spec, loglik, rank in table.filter(kind="candidate").select("spec", "loglik", "rank").iter_rows():
    print(f"{spec:>4}: loglik {loglik:.4f} a row, rank {rank}")
```

```text
regimes: 195 rows on average, the shortest 97
 k_1: loglik -1.4697 a row, rank 3
 k_4: loglik -1.4676 a row, rank 2
k_16: loglik -1.4675 a row, rank 1
k_64: loglik -1.4737 a row, rank 4
```

The planted shape (`16`) ranks first. A shape four times tighter (`64`) trails the constant hazard because it penalizes shorter regimes heavily.

## Leave the priors to the first rows

Explicit priors sit in the data's own units and control what looks surprising. Setting `covariance_prior` far too wide makes real shifts look ordinary, so `bocpd` stops flagging breaks.

1. **Omit `mean_prior` and `covariance_prior` by default.** `bocpd` estimates both automatically from the first `warm_rows` rows (emitting null during seeding).
2. **Match your data's squared units whenever you set `covariance_prior` explicitly**, using the within-regime variance of each feature.

Shift a small-scale column (spread `1e-3`) by four standard deviations at row 150 and check where row 299 estimates the regime began:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a column of spread 1e-3 whose mean jumps by 4e-3 (4 sigma) at row 150.
rng = np.random.default_rng(16)
x = 1e-3 * rng.standard_normal(300)
x[150:] += 4e-3
pl.DataFrame({"x": x}).write_parquet("small.parquet")

# 1 and 2. Compare automatic warm-up priors against four explicit covariance_prior scales.
for prior in (None, [1e-6], [1e-3], [1.0], [100.0]):
    cp = rp.spec.bocpd("cp", features=["x"], hazard_rows=250.0, degrees_of_freedom_prior=2.0, covariance_prior=prior)
    out = pl.scan_parquet("small.parquet").rheon.fit_predict([cp]).collect().unnest("cp")
    print(f"covariance_prior {prior}: at row 299 the regime began at row {299 - out['run_mode'][299]}")
```

```text
covariance_prior None: at row 299 the regime began at row 150
covariance_prior [1e-06]: at row 299 the regime began at row 150
covariance_prior [0.001]: at row 299 the regime began at row 0
covariance_prior [1.0]: at row 299 the regime began at row 0
covariance_prior [100.0]: at row 299 the regime began at row 0
```

Both the automatic prior (`None`) and the matching explicit variance (`[1e-6]`) pinpoint row 150 exactly. Any prior 1,000× too wide misses the shift completely.

## Choose the priors with the hazard

When you supply explicit priors, tune them alongside the hazard in a single `rp.eval.grid_search` pass.

1. **Omit the prior parameter you want to search from the `functools.partial` builder.**
2. **Add it to `param_grid`**, passing one list per grid point with one entry per feature (such as `"covariance_prior": [[0.01], [0.1], [1.0]]`). Every combination runs as a separate spec inside one model bank.
3. **Call `rp.eval.grid_search` with `scoring="loglik"`.**
4. **Inspect ranks and choice scores** just as in [Choose the hazard](#choose-the-hazard).

Search four `covariance_prior` scales at `hazard_rows=200.0` on `jumps.parquet`:

```python
# 1. Build a bocpd partial leaving covariance_prior free to search.
bocpd = functools.partial(
    rp.spec.bocpd, features=["x"], mean_prior=[0.0],
    mean_precision_prior=0.25, degrees_of_freedom_prior=2.0,
)
# 2. Wrap each scalar variance in a one-element list for the single feature.
grid = {"hazard_rows": [200.0], "covariance_prior": [[0.01], [0.1], [1.0], [10.0]]}
# 3. Evaluate all four priors by out-of-sample log-likelihood in one pass.
table = rp.eval.grid_search(pl.scan_parquet("jumps.parquet"), bocpd, grid, scoring="loglik")
# 4. Print each prior's mean log-likelihood and rank.
for prior, loglik, rank in table.filter(kind="candidate").select("covariance_prior", "loglik", "rank").iter_rows():
    print(f"covariance_prior {prior}: loglik {loglik:.4f} a row, rank {rank}")
```

```text
covariance_prior [0.01]: loglik -1.4921 a row, rank 4
covariance_prior [0.1]: loglik -1.4817 a row, rank 2
covariance_prior [1.0]: loglik -1.4729 a row, rank 1
covariance_prior [10.0]: loglik -1.4830 a row, rank 3
```

Log-likelihood peaks at `[1.0]`, matching the planted unit noise variance.

## Give the noise's variance when you know it

**When observation noise variance is known (for example, from sensor precision), pass `obs_var` to use the exact normal-normal conjugate model.** Every regime then learns only its mean under prior `N(mean_prior, obs_var / mean_precision_prior)` without spending early rows estimating variance.

1. **Pass `obs_var` as a scalar or one value per feature** in the data's squared units.
2. **Omit `degrees_of_freedom_prior`.** `obs_var` refuses `degrees_of_freedom_prior`, `robust_beta`, and `covariance_type="full"`.
3. **Specify the prior spread of regime means** with either `mean_precision_prior` (in rows of observation noise) or `covariance_prior` (the variance of regime means directly), never both.

Compare `obs_var=1.0` against the learned-variance model on `jumps.parquet`:

```python
# Compare learned variance vs. known obs_var=1.0 on jumps.parquet.
known = [
    rp.spec.bocpd("learned", hazard_rows=200.0, features=["x"], mean_prior=[0.0], covariance_prior=[1.0],
                  mean_precision_prior=0.25, degrees_of_freedom_prior=2.0),
    rp.spec.bocpd("known", hazard_rows=200.0, features=["x"], mean_prior=[0.0], obs_var=1.0, mean_precision_prior=0.25),
]
table = rp.eval.grid_search(pl.scan_parquet("jumps.parquet"), known, scoring="loglik")
for spec, loglik, rank in table.filter(kind="candidate").select("spec", "loglik", "rank").iter_rows():
    print(f"{spec:>7}: loglik {loglik:.4f} a row, rank {rank}")
```

```text
learned: loglik -1.4729 a row, rank 2
  known: loglik -1.4639 a row, rank 1
```

Supplying known noise variance avoids spending observations estimating spread in every new regime, lifting log-likelihood immediately.

## Temper single outlying rows

Without tempering, a single extreme outlier triggers a spurious changepoint and contaminates the new regime's mean. Setting `robust_beta` down-weights unlikely rows so isolated spikes pass harmlessly. Because genuine regime shifts initially look surprising, higher `robust_beta` delays detection of true shifts.

1. **Keep the default `covariance_type="diag"`.** `robust_beta` is refused with `"full"`.
2. **Standardize features before the bank.** Because the tempered predictive density depends on feature scale, compute z-scores `(pl.col("x") - rp.ops.ewm_mean("x", half_life=h, closed="left")) / rp.ops.ewm_std("x", half_life=h, closed="left")` with `lf.rheon.with_windows` (Polars' `with_columns` cannot evaluate window operators).
3. **Start at `robust_beta=0.1` and stay below `0.2`.** Larger values delay or miss genuine shifts. Across 50 streams with a 4-sigma shift, `0.1` detected every shift (at most 6 rows late, dated within 5 rows) while ignoring a 20-sigma spike. See *Tempering* in `bocpd`'s Notes for benchmarks from `0.15` to `0.5`.

Test standardized data containing a 20-sigma spike at row 200 and a true 4-sigma shift at row 400 across three tempering powers:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate standardized noise with a single 20-sigma spike at row 200 and a 4-sigma shift at row 400.
rng = np.random.default_rng(15)
x = rng.standard_normal(600)
x[200] = 20.0
x[400:] += 4.0
pl.DataFrame({"x": x}).write_parquet("outlier.parquet")

# 1 and 3. Compare untempered bocpd against robust_beta=0.1 and 0.3.
for beta in (None, 0.1, 0.3):
    cp = rp.spec.bocpd("cp", features=["x"], hazard_rows=250.0, covariance_type="diag", robust_beta=beta)
    out = pl.scan_parquet("outlier.parquet").rheon.fit_predict([cp]).collect().unnest("cp")
    began = [row - out["run_mode"][row] for row in (399, 599)]   # estimated regime start before and after shift
    print(f"robust_beta {beta}: p_change {out['p_change'][200]:.2f} on the outlier; "
          f"regime began at row {began[0]} before the shift, at row {began[1]} after it")
```

```text
robust_beta None: p_change 1.00 on the outlier; regime began at row 201 before the shift, at row 400 after it
robust_beta 0.1: p_change 0.00 on the outlier; regime began at row 0 before the shift, at row 401 after it
robust_beta 0.3: p_change 0.00 on the outlier; regime began at row 261 before the shift, at row 537 after it
```

Without tempering, the spike starts a fake regime at row 201. At `0.1`, the spike produces `p_change = 0.00` while the true shift is dated within one row of row 400 (row 401). At `0.3`, tempering over-forgives the shift and misdates both stretches (rows 261 and 537).

## Key parameters

Tune expected regime length, conjugate priors, and outlier resistance with these core `rp.spec.bocpd` parameters:

| parameter | default | effect |
|---|---|---|
| `hazard_rows` / `hazard` | `None` | Expected regime length in rows (`hazard_rows`) or clock units (`hazard`) under `hazard_kind="constant"`. |
| `hazard_kind` | `"constant"` | Sets geometric run lengths (`"constant"`) or peaked durations (`"neg_binomial"` using `hazard_k` and `hazard_p`). |
| `mean_prior` / `covariance_prior` | `None` | Conjugate prior mean and within-regime variance; omitted, both are set from the first `warm_rows` rows. Giving `mean_prior` keeps `prior_level="fixed"`. |
| `prior_level` | `"birth"` | Sets each newborn run's prior mean to the current posterior predictive level (`"birth"`) or shares one global prior mean across all runs (`"fixed"`). |
| `mean_precision_prior` / `degrees_of_freedom_prior` | `0.01` / `3`, or `d + 1 + (d + 1)/2` under `"full"` | How many rows the prior counts as: for the regime's mean, and through its degrees of freedom for the variance. |
| `warm_outlier_threshold` | `4.0` | How many standard deviations a value of the first rows may lie from the rest and still count in the variance they give the prior. Without it, one wild value at the start hides later breaks. |
| `obs_var` | `None` | Known observation noise variance per feature; switches to an exact normal-normal conjugate model and refuses `degrees_of_freedom_prior` and `robust_beta`. |
| `robust_beta` | `None` | Tempering power on `"diag"` predictive densities (start near `0.1` on standardized features) so single spikes do not trigger false breaks. |
| `max_break_date_error` | `0.5` | The most a break's date may be off by, as a share of how long ago the break was. Its main use is not to miss breaks: it keeps the runs a new regime needs, which `prune_below` alone would drop. Smaller is more exact and holds more runs. |

## Check that it worked

A hazard search succeeds when the rank-1 value falls strictly inside your grid and the choice `loglik` sits close to rank 1:

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` saying the spec has no target prediction to score | `scoring` stayed at `"mse"`, and `bocpd` predicts no target | pass `scoring="loglik"` |
| rank-1 hazard hits the smallest or largest value in the grid | the optimum may lie beyond that edge | extend the grid past that end and search again |
| choice `loglik` sits below rank 1 | earlier stretches selected a different hazard on some folds | report the choice `loglik`, which reflects out-of-sample selection |
| visible regime shifts produce no breaks | explicit priors are too wide for the data's scale | omit `mean_prior` and `covariance_prior`, or set them in the data's units |
| one outlying row resets the regime | the predictive density is untempered | add `robust_beta=0.1` with `covariance_type="diag"` on standardized features |

When a series switches back and forth among a small set of recurring regimes instead of starting a new regime at every break, switch to `hmm` in [Keep HMM states on their regimes](keep-hmm-states-on-their-regimes.md). To test regression residuals for structural breaks, see [Detect a break](detect-a-break.md).

## Next steps

Extend this workflow with related guides and references:

- [Date a regime with `bocpd`](detect-a-break.md#date-a-regime-with-bocpd) — read `run_mode` across grouped streams without misdating breaks.
- [`bocpd` model reference](../models/regimes.md#bocpd--how-long-has-this-regime-lasted) — run-length recursion, clock hazards, and tempering benchmarks.
- [Output fields for `bocpd`](../OUTPUTS.md#bocpd) — exact field types and null rules for `run_mode`, `p_change`, and `loglik`.
- [Choose a model's settings from the stream's own errors](../CALIBRATION.md) — how `rp.eval.grid_search` evaluates candidates out-of-sample.
