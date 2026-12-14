<!-- kind: reference -->
# Validation results

This reference page shows the experiments behind several defaults, run on a public minute-bar dataset, for anyone asking why a default is what it is.

To run these experiments again:

```sh
uv run python scripts/validate.py > docs/VALIDATION.md
```

- Data: public intraday (BTCUSDT 1m, Binance public dump, 2024-01-02..2024-01-11, 10 days)
- Rows: 14335, features: ['x0', 'x1', 'x2', 'x3'], targets: ['y0', 'y1']
- Polars 2.1.0, rheon 2.2.0

## How to read these tables

Each table reports strictly out-of-sample scores (`n`, `r2`, `ic`, `hit_rate`, `mse`) from `rp.eval.compare_specs` under matched memory and embargoes. Lower `mse` is better; a negative `r2` on noisy intraday returns means only that a streaming fit did not beat the hindsight mean of the scored stretch. Compare settings within each table to verify the default or recipe it governs:

| section | setting or recipe | what the table compares |
|---|---|---|
| [1. Solve schedule](#1-solve-schedule-solve_every-default--by-weight-half_life50-in-steady-state) | `ewridge` `solve_every` | default weight cadence (`ln 2 / 50`) against fixed clock divisors |
| [2. `standardize` default](#2-ewridges-standardize-default-false) | `ewridge` `standardize=False` | plain features against online `standardize=True` |
| [3. Elastic net `l1_ratio`](#3-elastic-net-l1_ratio) | `lasso` `l1_ratio=1` | pure lasso (`1.0`) against mixed L1/L2 penalties (`0.5`, `0.1`) |
| [4. Kalman `share_p`](#4-kalman-share_p-approximation) | `kalman` `share_p=False` | per-target covariance `P` against shared `P` across two targets |
| [5. Matched models](#5-models-at-matched-settings) | `ewridge`, `rls`, `kalman`, `lasso` | four linear families at matched `half_life` and `embargo` |
| [6. Z-scored features](#6-features-as-z-scores-the-per-standard-deviation-recipe) | streaming z-scores | raw features against `(x - ewm_mean) / ewm_std` per model and target |

## How the runs are set

The clock is the row count: a row is a minute, and every number in clock units on this page is a count of rows.

| rule | setting |
|---|---|
| **no target is learned before it is known** | `y0` is the next row's log return and `y1` the sum of the next five, so each is known 1 and 5 rows after its own row; each spec takes that as its `embargo`, and a spec with both targets (section 4) the longer, 5 |
| **the models are compared at matched memory** | every model at `half_life` = 500 rows, and `kalman`'s `coef_half_life` = 500 too; `ewridge` and `lasso` solve at their default cadence, once the weight learned since the last solve reaches `ln 2 / 50` of the fit's (every 10 rows at this half-life), so their coefficients lag a row-by-row fit; section 5 runs `ewridge` solved every row beside it |
| **`ewridge` is standardized in sections 1, 5 and 6** | each `ewridge` there runs with `standardize=True`, so section 1's default schedule is section 2's `std` row |
| **the features** | `x0` the row's log return, `x1` the last five's sum, `x2` and `x3` volume and trade count against their last 60 rows' mean and spread; section 6 also runs each as a z-score, `(x - rp.ops.ewm_mean(x, closed="left")) / rp.ops.ewm_std(x, closed="left")` at the same half-life |
| **the scores** | from `rp.eval.compare_specs`: `n` the rows scored, `r2` the out-of-sample R² against the target's mean over those rows, `ic` the correlation of the prediction with the target, `hit_rate` the share of rows whose sign it got right, `mse` the mean squared residual |

Every prediction is out-of-sample: each row is predicted before the model learns its target. A negative `r2` on financial data is normal. It means the model does worse than the target's mean over the rows scored, a mean no model could know in advance, not that anything is broken.

## 1. Solve schedule (`solve_every` default = by weight, half_life/50 in steady state)

Solving every `half_life/d` clock units, half_life = 500.0, on `y0`. The 7 schedules run as 7 specs in one pass over the rows (0.05s).

| divisor | n | r2 | ic | hit_rate | mse |
|---|---|---|---|---|---|
| 1 | 14283 | -0.00932632 | 0.0220544 | 0.497884 | 1.16218e-06 |
| 5 | 14283 | -0.0150868 | 0.00502826 | 0.497602 | 1.16881e-06 |
| 10 | 14283 | -0.0161021 | 0.00593309 | 0.497743 | 1.16998e-06 |
| 50 | 14283 | -0.00936753 | 0.0232117 | 0.497602 | 1.16223e-06 |
| 200 | 14283 | -0.0520132 | -0.0812793 | 0.497884 | 1.21133e-06 |
| 1000 | 14283 | -0.0646675 | -0.120803 | 0.496614 | 1.2259e-06 |

**Result:** lowest MSE at divisor 1 (mse 1.16218e-06). The default, a solve once the weight learned since the last reaches `ln 2 / 50` of the weight the fit holds: mse 1.16848e-06, r2 -0.0147959, ic -0.00132871. Until a clock schedule's first period has passed, `half_life/d` from the stream's start, the model solves on the default schedule, so even the longest cadence does not hold the fit of its first few rows for that whole period. After it, each schedule solves on its own clock. Divisor 1's MSE is 0.5% below the default's. Divisors 1, 5, 10 and 50 score within 0.6% of the default's MSE. Divisors 200 and 1000 score 3.7% and 4.9% worse than the default. Every schedule's r2 is below 0 here, so none predicts `y0` better than its mean over the rows scored.

## 2. `ewridge`'s `standardize` default (`False`)

| spec | n | r2 | ic | mse |
|---|---|---|---|---|
| plain | 14283 | -0.00384711 | -0.00559047 | 1.15587e-06 |
| std | 14283 | -0.0147959 | -0.00132871 | 1.16848e-06 |

**Result:** the default, `standardize=False`, scores an MSE of 1.15587e-06 against 1.16848e-06 standardized, so this table supports the default.

## 3. Elastic net `l1_ratio`

Lasso path [0.01, 0.001, 0.0001, 0.0]. `l1_ratio` = 1 is pure lasso; below 1 the penalty is part ridge. The lambda = 0 slot is excluded because `l1_ratio` cannot affect it.

| spec | slot | n | r2 | ic | mse |
|---|---|---|---|---|---|
| l1_100 | pred_y0__p0.0001 | 14283 | -0.00368412 | -0.0144557 | 1.15568e-06 |
| l1_100 | pred_y0__p0.001 | 14283 | -0.00088852 | -0.0124867 | 1.15246e-06 |
| l1_100 | pred_y0__p0.01 | 14283 | -0.00088852 | -0.0124867 | 1.15246e-06 |
| l1_50 | pred_y0__p0.0001 | 14283 | -0.00616189 | -0.00495868 | 1.15854e-06 |
| l1_50 | pred_y0__p0.001 | 14283 | -0.00088852 | -0.0124867 | 1.15246e-06 |
| l1_50 | pred_y0__p0.01 | 14283 | -0.00088852 | -0.0124867 | 1.15246e-06 |
| l1_10 | pred_y0__p0.0001 | 14283 | -0.0111905 | 0.00125633 | 1.16433e-06 |
| l1_10 | pred_y0__p0.001 | 14283 | -0.00367987 | -0.0144508 | 1.15568e-06 |
| l1_10 | pred_y0__p0.01 | 14283 | -0.00088852 | -0.0124867 | 1.15246e-06 |

**Result:** `l1_ratio=1`, the default, has the lowest MSE, or one equal to it in six digits, at 3 of 3 penalties, so the ridge part of an elastic net does not help here.

## 4. Kalman `share_p` approximation

Two targets (`y0` and `y1`) with very different noise levels. One spec holds both, so both wait the longer embargo. `P` is held in units of the noise, so with both targets on every row the shared `P` is each target's own and the two specs score the same: sharing saves work and changes no prediction. Both specs run in 0.02s total.

| spec | slot | target | n | r2 | ic | mse |
|---|---|---|---|---|---|---|
| per_target_p | pred_y0 | y0 | 14279 | -0.0191725 | -0.00737126 | 1.17372e-06 |
| per_target_p | pred_y1 | y1 | 14279 | -0.111299 | -0.0398119 | 5.51096e-06 |
| shared_p | pred_y0 | y0 | 14279 | -0.0191725 | -0.00737126 | 1.17372e-06 |
| shared_p | pred_y1 | y1 | 14279 | -0.111299 | -0.0398119 | 5.51096e-06 |

**Result:** the two specs score the same in every digit shown, so the default, `share_p=False`, costs no accuracy, only the work of a second `P`.

## 5. Models at matched settings

Each target under its own embargo, every model at the same memory ([How the runs are set](#how-the-runs-are-set)).

| spec | slot | target | n | r2 | ic | hit_rate | mse |
|---|---|---|---|---|---|---|---|
| ewridge | pred_y0 | y0 | 14283 | -0.0147959 | -0.00132871 | 0.499083 | 1.16848e-06 |
| ewridge_every_row | pred_y0 | y0 | 14283 | -0.0646675 | -0.120803 | 0.496614 | 1.2259e-06 |
| rls | pred_y0 | y0 | 14283 | -0.0644381 | -0.120948 | 0.496543 | 1.22564e-06 |
| kalman | pred_y0 | y0 | 14283 | -0.0646765 | -0.120801 | 0.496826 | 1.22591e-06 |
| lasso | pred_y0__p0 | y0 | 14283 | -0.0147995 | -0.00132934 | 0.499083 | 1.16848e-06 |
| lasso | pred_y0__p0.0001 | y0 | 14283 | -0.00368412 | -0.0144557 | 0.504374 | 1.15568e-06 |
| lasso | pred_y0__p0.001 | y0 | 14283 | -0.00088852 | -0.0124867 | 0.500071 | 1.15246e-06 |
| ewridge | pred_y1 | y1 | 14279 | -0.052132 | -0.00735021 | 0.495413 | 5.21755e-06 |
| ewridge_every_row | pred_y1 | y1 | 14279 | -0.111272 | -0.0398077 | 0.493452 | 5.51082e-06 |
| rls | pred_y1 | y1 | 14279 | -0.110781 | -0.0400024 | 0.493452 | 5.50839e-06 |
| kalman | pred_y1 | y1 | 14279 | -0.111299 | -0.0398119 | 0.493452 | 5.51096e-06 |
| lasso | pred_y1__p0 | y1 | 14279 | -0.0521462 | -0.00735635 | 0.495413 | 5.21762e-06 |
| lasso | pred_y1__p0.0001 | y1 | 14279 | -0.0411806 | -0.0268843 | 0.499335 | 5.16324e-06 |
| lasso | pred_y1__p0.001 | y1 | 14279 | -0.00456231 | -0.0246413 | 0.494292 | 4.98165e-06 |

**Result:** the lowest MSE is on `y0` `lasso`'s `pred_y0__p0.001`, and on `y1` `lasso`'s `pred_y1__p0.001`. `ewridge` at its default cadence scores a lower MSE than solved every row on 2 of 2 targets, so the default cadence costs no accuracy here. Every r2 is below 0: no model predicts either target better than its mean over the rows scored.

## 6. Features as z-scores (the per-standard-deviation recipe)

The models of section 5 on the raw features and on each feature in units of its current spread, as [Scale a feature by its spread](how-to/scale-a-feature-by-its-spread.md) makes it, `(x - rp.ops.ewm_mean(x, half_life=500, closed="left")) / rp.ops.ewm_std(x, half_life=500, closed="left")`, computed as columns by `rp.stream.with_windows`. A z-scored feature's coefficient is a response per standard deviation of the feature as it is now, where a raw one is per unit. A z-scored feature fits better where the target moves with the feature relative to its volatility. Each row is scored against the rows before it, so the second row has no spread yet and the z-scored models learn nothing from it: one row fewer than the raw ones. The same embargoes and memory as section 5.

| spec | target | features | n | r2 | ic | mse |
|---|---|---|---|---|---|---|
| ewridge | y0 | z-scores | 14282 | -0.0110684 | -0.002777 | 1.16427e-06 |
| ewridge | y0 | raw | 14283 | -0.0147959 | -0.00132871 | 1.16848e-06 |
| ewridge_every_row | y0 | z-scores | 14282 | -0.0503423 | -0.125776 | 1.20949e-06 |
| ewridge_every_row | y0 | raw | 14283 | -0.0646675 | -0.120803 | 1.2259e-06 |
| kalman | y0 | z-scores | 14282 | -0.0504322 | -0.125399 | 1.20959e-06 |
| kalman | y0 | raw | 14283 | -0.0646765 | -0.120801 | 1.22591e-06 |
| rls | y0 | z-scores | 14282 | -0.0503489 | -0.125772 | 1.2095e-06 |
| rls | y0 | raw | 14283 | -0.0644381 | -0.120948 | 1.22564e-06 |
| ewridge | y1 | z-scores | 14278 | -0.0390449 | -0.00407214 | 5.15298e-06 |
| ewridge | y1 | raw | 14279 | -0.052132 | -0.00735021 | 5.21755e-06 |
| ewridge_every_row | y1 | z-scores | 14278 | -0.0530974 | -0.00725888 | 5.22268e-06 |
| ewridge_every_row | y1 | raw | 14279 | -0.111272 | -0.0398077 | 5.51082e-06 |
| kalman | y1 | z-scores | 14278 | -0.0536358 | -0.00722947 | 5.22535e-06 |
| kalman | y1 | raw | 14279 | -0.111299 | -0.0398119 | 5.51096e-06 |
| rls | y1 | z-scores | 14278 | -0.0531129 | -0.00726301 | 5.22275e-06 |
| rls | y1 | raw | 14279 | -0.110781 | -0.0400024 | 5.50839e-06 |

**Result:** the z-scored features score a lower MSE than the raw ones in 8 of 8 pairs of a model and a target. No default rides on this: the recipe is one you apply to the features yourself.
