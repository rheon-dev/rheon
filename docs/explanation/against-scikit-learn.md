<!-- kind: explanation -->
# rheon against scikit-learn

If you already fit streaming regressions with scikit-learn, this guide compares rheon's regressions against scikit-learn's `SGDRegressor.partial_fit`, explaining how they differ and where each wins.

**rheon's main regressions solve exactly from running statistics, whereas scikit-learn's streaming estimator takes first-order gradient steps.** [`SGDRegressor.partial_fit`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDRegressor.html) is a stochastic optimizer whose fit depends on the learning rate, schedule, feature scaling, and row order. By contrast, `ewridge`, `rls`, `lasso`, `huber`, and `quantile` maintain running statistics and solve directly from them, requiring no learning rate. With decay disabled (`half_life=float("inf")`) and `ridge=0`, `ewridge` matches ordinary least squares from `numpy.linalg.lstsq` to `2e-13` regardless of row order. rheon's direct counterpart to `SGDRegressor` is [`sgd`](../models/regression.md#sgd--stochastic-gradient-descent), a lightweight `O(k)` baseline. At the same constant step size, `sgd` matches `SGDRegressor`'s R² to four decimal places because both run the same recursion.

## What a prediction saw

**Every contender reaches the noise ceiling on a stationary stream; gaps on drifting data reflect how stale each prediction is.** The benchmark ran on 2026-09-08 via `scripts/sklearn_comparison.py` against scikit-learn 1.9.0 over a 100,000-row synthetic stream with `k = 20` features. Each contender used its best setting from a parameter sweep. In this run, `ewridge` solves on every row (throughput re-measured on 2026-09-29 on the same stream). The noise ceiling is the R² of the true generating signal:

| contender | R² stationary | R² drifting | rows/sec | what a prediction saw |
|---|---:|---:|---:|---|
| noise ceiling | 0.9831 | 0.9923 | | |
| `SGDRegressor`, row by row | 0.9829 | 0.9899 | 3,400 | every prior row |
| `SGDRegressor`, batches of 1,000 | 0.9830 | 0.9820 | 2,200,000 | every row before its *batch* |
| `rheon.spec.sgd` | 0.9826 | 0.9906 | 6,000,000 | every prior row |
| `rheon.spec.ewridge` | **0.9831** | **0.9907** | 480,000 | every prior row |

In fast batched mode, scikit-learn updates only once every 1,000 rows, leaving predictions up to 999 rows stale and dropping drifting R² to 0.9820. Calling `partial_fit` row by row eliminates that lag, but Python's per-call overhead slows throughput to 3,400 rows per second.

## What one fit can hold

**Beyond single-target updates, the two libraries differ in how much structure one fit shares:**

| capability | scikit-learn | rheon |
|---|---|---|
| a grid of six penalties | 3.8× work: six separate estimators | 1.6× work: one [Gram](../GLOSSARY.md#fitting-a-model), six solves |
| several targets | one estimator per target | one shared `X'X` |
| one fit per group | manual dictionary of estimators | `group=`, one isolated state per group |
| standardization | a `StandardScaler` fit on the full frame leaks future means and spreads | strictly streaming, so it cannot leak |
| chunking | batch boundaries change gradient steps | chunk invariance enforced by tests |
| saved model | Python pickle | versioned binary state portable across operating systems |

## Where each one wins

**Exact solves win decisively during the first hundred rows of every group.** An exact solver locks onto the solution as soon as its Gram `X'X` reaches full rank (roughly `k` rows), whereas a first-order method needs roughly `1/eta` rows per direction (with learning rate `eta`). Across 500 groups of 200 rows at `k = 20`, `ewridge` scores an R² of 0.9693 on rows 25 to 50, compared with 0.7277 for `SGDRegressor` at its best setting.

**At very high dimensionality (`k = 10,000`), first-order gradient steps beat exact solves, and `sgd` beats both.** At `k = 10,000`, `ewridge` holds a `(k+1)²` matrix occupying 800 MB of an 860 MB state, updating its lower triangle on every row (or per block under `gram_block_rows`). Updates alone ran at 185 rows per second, or 344 with `gram_block_rows=1024`. That benchmark ran on 2026-11-08 over 2,000 rows under machine load 9 to 18, setting `min_weight` above the row count to skip solves.

Solving adds a full matrix factorization. With `solve_every=inf` and `max_rows_between_solves=1000` (solving strictly every 1,000 rows), those same rows ran at 171 rows per second, or 584 with `gram_block_rows=256` (2026-11-08, load 16 to 21). A finite `solve_every` triggers extra solves during warm-up because the model also solves whenever its weight grows by about 1.4% before the first period elapses. With fewer rows than coefficients, no fit was ready to predict any row.

In that same benchmark, `sgd` at learning rate `0.2 / k` ran at 25,678 rows per second in 0.89 MB of state, outpacing batched `SGDRegressor` at 19,180 rows per second. Run `scripts/sklearn_comparison.py` to print the complete tables and parameter grids swept for each contender.

**scikit-learn wins on the broader ecosystem surrounding a model:** pipelines, `GridSearchCV`, probability calibration, and a much larger community of extensions.

For side-by-side API translation tables covering scikit-learn, statsmodels, arch, river, and Polars window expressions, see [Coming from other libraries](coming-from-other-libraries.md).
