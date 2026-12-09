<!-- kind: how-to -->
# Choose a model's settings from the stream's own errors

Use `rp.eval.grid_search` to tune model settings directly from a stream's out-of-sample residuals and measure unbiased selection performance in one pass. This workflow tunes how fast a model forgets (`half_life`), how strongly it regularizes (`ridge`), how quickly coefficients adapt (`coef_half_life`, `learning_rate`), and how often a regime detector expects changes (`hazard_rows`, `hazard`).

## Prerequisites

Before running a grid search, make sure you have:

- rheon, Polars, and NumPy installed (each recipe on this page generates its own synthetic data and does not require [example data](EXAMPLE-DATA.md)).
- A clock-ordered stream saved on disk so `pl.scan_parquet` can read it lazily as a [query](GLOSSARY.md#the-model-bank-and-what-it-reads) (a Polars `LazyFrame`).
- A model [spec](GLOSSARY.md#the-model-bank-and-what-it-reads) and the list of values to evaluate — its [grid](GLOSSARY.md#grids).

## Choose a half-life with `rp.eval.grid_search`

Use this pattern for any parameter a spec accepts directly as a list: `half_life` on any decaying model, `ridge` and `feature_sets` on `ewridge`, and `penalties` on `lasso`. Because a model bank predicts every row before learning from it, every residual is strictly out-of-sample, so each setting is judged on rows it has never seen.

1. **Pass a list of values directly to the spec.** The spec fits each value as a grid point in one pass ([Find an output field by what it holds](how-to/find-an-output-field.md) explains how output fields are named). Fitting a grid inside one spec runs 13% to 28% faster than running a separate spec per value (measured for five half-lives on one thread; see [How a grid shares its work](explanation/grids-and-instances.md#how-a-grid-shares-its-work)).
2. **Call `rp.eval.grid_search` with the query and spec.** It reads the file once through a single bank and splits the stream into `n_splits` sequential test spans (5 by default). Before each span, it selects the best grid point using only earlier rows. The returned table includes one row per [grid point](GLOSSARY.md#grids) and target, plus one summary row for the out-of-sample selection per target.
3. **Deploy the rank-1 grid point on future rows.** Retrieve it from `table.filter(kind="candidate")` where `rank` equals 1.
4. **Report the selection error from `table.filter(kind="choice")` rather than the rank-1 error.** Each test span evaluates the grid point chosen from strictly earlier rows, giving an unbiased estimate of live accuracy without selection bias.

This recipe tunes `half_life` on a stream whose true slope drifts over time:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Generate synthetic data: y = b * x0 + 0.5 * x1 + noise, where b drifts as a random walk.
rng = np.random.default_rng(9)
n = 40_000
x0, x1, e = rng.standard_normal((3, n))
b = 1.0 + np.cumsum(rng.normal(0, 0.01, n))
pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": b * x0 + 0.5 * x1 + e}).write_parquet("wander.parquet")

# 1. Define one grid spec spanning five half-lives over the same input rows.
grid = rp.spec.ewridge(
    "grid", targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0,
    half_life=[25.0, 100.0, 400.0, 1_600.0, 6_400.0],
)
# 2. Evaluate all five half-lives in one pass across 5 sequential test spans.
table = rp.eval.grid_search(pl.scan_parquet("wander.parquet"), grid)

# 3. Print each half-life's out-of-sample MSE, rank, and how many spans selected it.
for half_life, mse, rank, chosen in table.filter(kind="candidate").select("half_life", "mse", "rank", "folds_chosen").iter_rows():
    print(f"half-life {half_life:>6.0f}: mse {mse:.4f}, rank {rank}, chosen for {chosen} of 5 spans")
# 4. Print the unbiased selection error to report.
print(f"choosing from earlier rows only: mse {table.filter(kind='choice')['mse'].item():.4f}")
```

```text
half-life     25: mse 1.0556, rank 3, chosen for 0 of 5 spans
half-life    100: mse 1.0278, rank 1, chosen for 5 of 5 spans
half-life    400: mse 1.0425, rank 2, chosen for 0 of 5 spans
half-life   1600: mse 1.1833, rank 4, chosen for 0 of 5 spans
half-life   6400: mse 1.8327, rank 5, chosen for 0 of 5 spans
choosing from earlier rows only: mse 1.0278
```

A half-life of 100 rows achieves the lowest error. At 25 rows, the model forgets too quickly and fits noise; at 6,400 rows, it averages across an outdated slope. Because every test span chose 100, the `"choice"` MSE and rank-1 MSE are identical.

**Select on earlier rows and evaluate on later rows.** Reporting the lowest error across the full evaluation period is optimistic because it favors whichever grid point had favorable noise ([Why the best error over a grid is optimistic](explanation/grids-and-instances.md#why-the-best-error-over-a-grid-is-optimistic)). `rp.eval.grid_search` splits the stream just like scikit-learn's `TimeSeriesSplit(n_splits)` and evaluates every grid point on the exact same rows. See the [`rp.eval.grid_search` docstring](https://rheon-dev.github.io/rheon/eval.html#rheon.polars.eval.grid_search) for split boundaries, keyword arguments, and output columns. The `kind` column identifies each row type:

| `kind` | meaning |
|---|---|
| `"candidate"` | one slot (one target at one grid point), with its `rank` and `folds_chosen` (how many spans selected it) |
| `"selected"`, `"averaged"` | the spec's online `emit_selected` or `emit_averaged` prediction when enabled; evaluated on the same rows but never ranked or chosen |
| `"choice"` | out-of-sample error earned by selecting from rows before each span — the figure to report |

When the optimal setting shifts over time, switch dynamically on every row with `emit_selected` instead; [Choose among a grid's settings as the stream runs](how-to/choose-among-a-grid-online.md) compares online selection with fixing one setting. To reproduce the same split calculation manually on an existing output frame, see [Choose on one half, and report on the other](how-to/choose-among-a-grid-online.md#choose-on-one-half-and-report-on-the-other).

## Choose a setting that takes no list

Use this pattern for settings that a spec does not accept as a grid list. Examples include `kalman`'s `coef_half_life` (where a list sets per-coefficient speeds rather than a grid), `sgd`'s `learning_rate`, `holt`'s `trend_half_life`, and `bocpd`'s `hazard_rows` or `hazard`.

1. **Create a spec builder with `functools.partial`** that fixes all shared keyword arguments.
2. **Pass the builder and a `param_grid` dictionary to `rp.eval.grid_search`.** It builds one spec per grid point and fits every spec together in one bank during a single read of the file.
3. **Read the winner and selection error as in [steps 3 and 4](#choose-a-half-life-with-rpevalgrid_search)** of the half-life search.

For a full runnable example of this pattern, see [Search the rate from the stream's own errors](how-to/choose-a-learning-rate.md#search-the-rate-from-the-streams-own-errors).

## Score a target that looks ahead

Use this pattern whenever a target depends on future rows, such as a 10-row forward return. Because a row's residual stays unknown until its forward window closes, omitting `gap` lets the pre-span selection peek at targets that extend into the test span.

1. **Materialize the target as an input column before the bank** using `with_windows` or `with_columns` ([Make the target a column before the bank](how-to/make-a-target-that-looks-ahead.md#make-the-target-a-column-before-the-bank)). `rp.eval.grid_search` evaluates predictions against a target column, so it rejects any spec carrying a [formula target](GLOSSARY.md#fitting-a-model).
2. **Find the maximum look-ahead in rows.** For row-counted targets, use the exact row count; for targets defined by a clock span, use the maximum number of rows any window can span.
3. **Pass that row count as `gap=` to `rp.eval.grid_search`.** It drops those buffer rows between the selection history and the start of each test span.
4. **Read the winner and selection error as in [steps 3 and 4](#choose-a-half-life-with-rpevalgrid_search)** of the half-life search.

## Choose each setting

Each linked how-to plants known ground truth, runs `rp.eval.grid_search` over the parameter, and compares each value's error against the unbiased selection error. You can search `pa`'s `c` and `ftrl`'s `alpha` the same way as `learning_rate`, though [Choose a learning rate](how-to/choose-a-learning-rate.md) sets them analytically from their definitions instead.

| setting | model | how to search it | how-to |
|---|---|---|---|
| `half_life` | every model that decays | list in one spec | [Choose a half-life](#choose-a-half-life-with-rpevalgrid_search) |
| `ridge` | `ewridge` | list in one spec | [Choose a ridge and a half-life](how-to/choose-a-ridge-and-half-life.md#choose-a-ridge) |
| `ridge` and `half_life` | `ewridge` | both lists in one spec | [Choose a ridge and a half-life](how-to/choose-a-ridge-and-half-life.md#choose-the-ridge-and-the-half-life-together) |
| `coef_half_life` | `kalman` | one spec per value | [Choose a Kalman filter's drift speed](how-to/choose-a-kalman-drift-speed.md#choose-the-speeds-from-the-streams-own-errors) |
| `q` | `kalman` | one spec per value | [Set the process noise outright](how-to/choose-a-kalman-drift-speed.md#set-the-process-noise-outright) |
| `learning_rate` | `sgd` | one spec per value | [Choose a learning rate](how-to/choose-a-learning-rate.md#search-the-rate-from-the-streams-own-errors) |
| `half_life` and `trend_half_life` | `holt` | one spec per `trend_half_life`, each with a `half_life` list | [Choose Holt's smoothing](how-to/choose-holts-smoothing.md#choose-the-half-lives-from-the-streams-own-errors) |
| `hazard_rows` or `hazard`, and priors | `bocpd` | one spec per value, evaluated by `loglik` | [Choose a changepoint hazard](how-to/choose-a-changepoint-hazard.md) |
| `n_clusters`, `n_components`, `huber_delta` | `kmeans`, `hmm`, robust losses | not suited to error search | [What this cannot choose](#what-this-cannot-choose) |

## What this cannot choose

`kmeans`'s `n_clusters`, `hmm`'s `n_components`, and `huber_delta` have no fixed out-of-sample error metric that `rp.eval.grid_search` can optimize directly. See the Notes section of the [`rp.eval.grid_search` docstring](https://rheon-dev.github.io/rheon/eval.html#rheon.polars.eval.grid_search) for why each fails standard error selection and what to use instead.

## Check that it worked

A grid search succeeded when the returned table contains a `"choice"` row for every target and the rank-1 grid point meets your deployment constraints. Use this troubleshooting table to interpret common results:

| what you see | meaning | action |
|---|---|---|
| raises `ValueError` naming row counts and the grid point with the fewest predictions | the initial selection window holds `n // (n_splits + 1)` rows (plus up to `n_splits` remainder rows) minus `gap`, and only rows where every grid point predicts count — a long warm-up (`min_weight`, `warm_rows`) left zero usable rows | reduce `n_splits` to lengthen the first window, shrink `gap`, shorten the warm-up, or feed more rows |
| `"choice"` error is higher than rank-1 error | earlier spans chose a different grid point than the overall winner (as in [the Holt recipe](how-to/choose-holts-smoothing.md#choose-the-half-lives-from-the-streams-own-errors)) | report the `"choice"` error — it reflects true out-of-sample selection |
| `"choice"` error equals rank-1 error | every span selected the same grid point (as in the half-life recipe above) | report either figure |
