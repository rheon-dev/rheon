<!-- kind: reference -->
<!--
scripts/outputs_doc.py writes this page from each model's plainest spec, the
one tests/test_model_registry.py builds. tests/test_outputs_doc.py regenerates
it and fails on any difference, so a new field cannot ship undocumented and a
removed one cannot linger. Do not edit this page by hand: change the
generator, then run `uv run python scripts/outputs_doc.py > docs/OUTPUTS.md`.
-->
# What each model writes

This reference page lists the fields each model writes into its output column,
one section per model, for a reader who wants to know what a field holds, its
type, and when it is null. Every spec adds one column to the output, named after
the spec, and its value in each row is a record of these fields. The tables are
generated from the code, and a test fails when they differ from it.
`rp.spec.output_fields(spec)` answers the same question at runtime, for the
exact spec you built.

| family | models |
|---|---|
| [Regression models](models/regression.md) | [`ewridge`](#ewridge) · [`rls`](#rls) · [`lasso`](#lasso) · [`kalman`](#kalman) · [`huber`](#huber) · [`quantile`](#quantile) · [`expectile`](#expectile) · [`sgd`](#sgd) · [`fm`](#fm) · [`pa`](#pa) · [`ftrl`](#ftrl) · [`glm`](#glm) · [`tobit`](#tobit) · [`isotonic`](#isotonic) |
| [Forecasting, kernels, and trees](models/forecasting-and-trees.md) | [`holt`](#holt) · [`ar`](#ar) · [`sarima`](#sarima) · [`vector_ar`](#vector_ar) · [`krls`](#krls) · [`knn_regressor`](#knn_regressor) · [`hoeffding_tree_regressor`](#hoeffding_tree_regressor) · [`amf_regressor`](#amf_regressor) · [`hat_regressor`](#hat_regressor) · [`sgt_regressor`](#sgt_regressor) · [`amrules`](#amrules) · [`arf_regressor`](#arf_regressor) · [`dynamic_factor`](#dynamic_factor) · [`online_bagging_regressor`](#online_bagging_regressor) |
| [Covariance, moments, and dependence](models/covariance-and-moments.md) | [`ew_cov`](#ew_cov) · [`pca`](#pca) · [`ewm_moments`](#ewm_moments) · [`marginal`](#marginal) · [`deco`](#deco) · [`rcov`](#rcov) · [`audit`](#audit) · [`spectral`](#spectral) · [`dependence`](#dependence) |
| [Volatility, distributions, and sketches](models/volatility-and-distributions.md) | [`garch`](#garch) · [`dcc`](#dcc) · [`realized`](#realized) · [`power_variation`](#power_variation) · [`dist_fit`](#dist_fit) · [`tdigest`](#tdigest) · [`ddsketch`](#ddsketch) |
| [Clustering and classification](models/clustering.md) | [`kmeans`](#kmeans) · [`gmm`](#gmm) · [`micro`](#micro) · [`ew_class`](#ew_class) · [`hoeffding_tree_classifier`](#hoeffding_tree_classifier) · [`amf_classifier`](#amf_classifier) · [`hat_classifier`](#hat_classifier) · [`sgt_classifier`](#sgt_classifier) · [`arf_classifier`](#arf_classifier) · [`online_bagging_classifier`](#online_bagging_classifier) · [`online_boosting_classifier`](#online_boosting_classifier) · [`knn_classifier`](#knn_classifier) · [`multinomial`](#multinomial) · [`ordinal`](#ordinal) |
| [Sequential tests and regimes](models/regimes.md) | [`seqtest`](#seqtest) · [`corrchange`](#corrchange) · [`bocpd`](#bocpd) · [`hmm`](#hmm) · [`hawkes`](#hawkes) |
| [Bandits and anomaly detection](models/bandits-anomalies.md) | [`bandit`](#bandit) · [`half_space_trees`](#half_space_trees) · [`random_cut_forest`](#random_cut_forest) |

## Common fields by role

Across model families, output fields fall into four operational roles:

| role | common fields | where defined |
|---|---|---|
| **Predictions and estimates** | `pred_<t>`, `resid_<t>`, `coef`, `forecast_<h>_<t>`, `class`, `p_<label>`, `cluster`, `arm`, `score` | [Fields most models write](#fields-most-models-write) and each model's table |
| **Uncertainty and intervals** | `pred_std_<t>`, `se_coef`, `lo_c<level>_<t>`, `hi_c<level>_<t>`, `conformal_p_<t>`, `q<level>_<t>`, `es<level>_<t>`, `var_<h>_<t>` | [`kalman`](#kalman), [`dist_fit`](#dist_fit), [`garch`](#garch), and [DIAGNOSTICS.md](DIAGNOSTICS.md#conformal-intervals) |
| **Readiness and withholding** | `weight_sum`, `settled_frac`, `withheld_reason`, `support_coef`, `weight_sum_<t>`, `scored_clock`, `learned_clock`, `known_clock` | [Fields most models write](#fields-most-models-write) and [What is not listed](#what-is-not-listed) |
| **Diagnostics, scale, and breaks** | `sigma_<t>`, `zscore_<t>`, `huber_scale_<t>`, `mahal`, `p_change`, `run_length`, `flag`, `log_e_pos_<t>`, `lm_jump_<t>` | [What is not listed](#what-is-not-listed), [DIAGNOSTICS.md](DIAGNOSTICS.md), and [`bocpd`](#bocpd) / [`corrchange`](#corrchange) / [`seqtest`](#seqtest) |

## The fields of your own spec

A spec of your own can carry a grid, several targets or another name, and
each changes its fields' names. Ask the spec itself:
`rp.spec.output_fields` lists every field it writes, and
`rp.spec.output_index` gives each field with the target, ridge and
half-life its name encodes, and its dtype. Here a spec with two half-lives
and two ridge values has four predictions of `y`, one per pair:

```python
from rheon import polars as rp

grid = rp.spec.ewridge(
    "ridge", targets=["y"], features=["x0", "x1"],
    half_life=[100.0, 500.0], ridge=[1e-6, 0.5],  # a grid: one fit per pair of values
)
print(rp.spec.output_fields(grid))  # every field, by name
index = rp.spec.output_index(grid)  # every field, with the values its name encodes
for row in index.filter(kind="pred").select("field", "target", "ridge", "half_life").iter_rows():
    print(*row)
```

```text
['pred_y__r0.000001@h100', 'resid_y__r0.000001@h100', 'pred_y__r0.5@h100', 'resid_y__r0.5@h100', 'weight_sum@h100', 'settled_frac@h100', 'withheld_reason@h100', 'coef@h100', 'support_coef@h100', 'pred_y__r0.000001@h500', 'resid_y__r0.000001@h500', 'pred_y__r0.5@h500', 'resid_y__r0.5@h500', 'weight_sum@h500', 'settled_frac@h500', 'withheld_reason@h500', 'coef@h500', 'support_coef@h500']
pred_y__r0.000001@h100 y 1e-06 100.0
pred_y__r0.5@h100 y 0.5 100.0
pred_y__r0.000001@h500 y 1e-06 500.0
pred_y__r0.5@h500 y 0.5 500.0
```

## Field names

Each table lists the fields of the model's plainest spec, whose target is
`y` and whose features are `x0`, and `x1` where the model needs two. Your
own spec's fields carry your column names in their place.

**Every name follows one grammar, which is stable.** Read left to right, a
name is the kind (`pred`, `abs_resid`, `lag_corr`), then its qualifier, then
the target or the columns it is about (`_<t>`, `_<f>`, `_<a>_<b>`), then the
grid point after `__` and the instance after `@`. An instance is the part of
the model that fits one half-life of a grid. A qualifier is a number
glued to the letter that says what it is: `q` a quantile level, `c` a
conformal coverage level, `l` a lag (`abs_resid_q0.05_y`, `pinball_q0.9_y`,
`lo_c0.9_y`, `mahal_q0.99`, `lag_corr_l1_x0_x1`). The grid point
uses letters too, `r` a ridge and `p` a lasso penalty, and the instance `h`,
a half-life. A thing the spec has several of is numbered where it is named,
glued to its word: a principal component `pc0` (`pc0_var`), an `hmm` state
`state0` (`filtered_state0`), a `kmeans` center `cluster0`
(`coef_cluster0_x1`). A number in a name renders as a plain decimal in
`[1e-6, 1e7)`, as `0.000001`, and in compact scientific notation outside
it, as `1e-300`. [Find an output field by what it
holds](how-to/find-an-output-field.md) builds a grid and reads its fields.

| in a name | stands for | in this page's tables |
|---|---|---|
| `<t>` | a target: its column, its `name`, or a formula target's alias | `y` |
| `<f>` | a feature | `x0`, `x1` |
| `<a>`, `<b>` | the two columns of a pair | `x0`, `x1` |
| `<j>` | a state's index | `0`, `1` |
| `<label>` | a class label | `a`, `b` |
| `<arm>` | an arm name | `a`, `b` |
| `__r<ridge>` | one value of a `ridge` grid | |
| `__<set>` | one of the `feature_sets`, with one ridge value | |
| `__<set>_r<ridge>` | one of the `feature_sets`, with one value of a `ridge` grid | |
| `__p<penalty>` | one value of `penalties` | `__p0.1`, `__p0` |
| `@h<half_life>` | one half-life of a grid, at the end of every field's name: `weight_sum@h500`, or `weight_sum@h10m` for a duration | |

EW, in a *what it holds* cell, is short for exponentially weighted.

## Field types

A field's dtype is the type the bank declares to Polars before it reads a
row, as `rp.spec.output_index(spec)` lists it:

| dtype | the Polars type |
|---|---|
| `f64` | `Float64` |
| `i64` | `Int64` |
| `bool` | `Boolean` |
| `list[f64]` | `List(Float64)`: `coef` and the fields laid out like it. A list stores nothing for a null row, and `coef` is null on most rows. For an `(n, k)` matrix, `k` the height of `rp.spec.coef_index(spec)`, keep the rows that carry it and fix their width. For the output `out` of a spec named `m`: `out.select(pl.col("m").struct.field("coef")).filter(pl.col("coef").is_not_null()).select(pl.col("coef").list.to_array(k)).to_series().to_numpy()` |
| `list[list[f64]]` | `List(List(Float64))`: `smoothed_coef` and `smoothed_se_coef` under `embargo` or a formula target, one inner list per emitting release on that row (null when zero releases emitted), and per-target `smoothed_coef_<t>` and `smoothed_se_coef_<t>` under `smooth_span`, one inner list of `<t>`'s coefficients per span the row closes (null when none) |
| `enum` | an `Enum` of its values, in their order: an `ew_class` spec's `classes` for `class`, a `bandit` spec's `arms` for `arm`, a grid's slots for `selected_<t>` |
| `cat` | a `Categorical`: `withheld_reason`, one of twenty reasons, and a `dist_fit` target's `withheld_reason_<t>`. The reasons are an open set that grows as models are added, and an `Enum` of one release's list would be another dtype in the next, so the outputs of two releases would not stack, join or compare; a `Categorical` is one dtype whatever values it holds |
| `clock` | the clock column's own type, an integer clock in its own width; with no clock, `Int64`, the group's row index |
| `list[clock]` | `List(<clock>)`: `smoothed_for` and `smoothed_for_<t>` under `embargo`, a formula target or `smooth_span`, parallel to the row's smoothed lists (null when none was emitted) |

**Every integer is an `Int64`**, in a field and in every frame the bank and
`rp.spec` return: a count, a state, a cluster label, a position, a row's
index. It is Polars' own default integer, so a join, a concatenation or a
comparison between two frames never meets two widths. Only the clock values
differ, in a field or in a frame such as `groups()`' `clock_last`: an
integer clock keeps its own width.

## When a field is null

**Every field is null on a skipped row**: a row whose features or weight
hold a null, or a value that counts as one (NaN, ±inf, or a magnitude above
`1e100`). The model learns nothing from such a row. `audit` skips no row:
it reads every row and counts what it cannot use. A row of weight 0 is
not skipped: it is predicted, and the model learns nothing from it.

**Most of a model's own fields are also null on a withheld row**: a row
whose outputs a gate held back, or whose fit cannot be trusted there.
`withheld_reason` names which ([Warm-up gates](MODELS.md#warm-up-gates)). Each
table's last column, *also null*, says where a field is null besides a
skipped row, and *withheld* there means such a row.

## When a field is known

**Each table's last column, *known at*, says from when a field may be
used.** A field known at *its row* uses nothing from the row's own target:
a prediction, an interval, `weight_sum`, a diagnostic of the fit as it
stood. It may be read on the row, as an input to a decision made there. A
field known at *the row's known time* reads the row's target: a residual
and what is formed from it (`zscore`, `pit`, a log score), or a fit written
after the row is learned (`coef`, `se_coef`). Its value on a row is not
available until the target is, which is the row's clock with no delay, its
clock plus the `embargo`, or its `label_clock` value; a model fed it as a
feature of the same row would read the future. `emit_clocks` writes that
time as `known_clock`. A model with no target writes only fields known at
its row.

## Fields most models write

Four fields appear in nearly every model's table, and are defined here once:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `weight_sum` | `f64` | the accumulated weight before the model learns this row, and before the row's own decay; under `outlier_threshold`, of the weights the rows were learned at | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row: `1 - 2^(-T/half_life)`, with `T` the decay time seen so far, so 0.5 at one half-life and 0.75 at two. `min_settled_frac` gates on it | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null: `below_min_settled_frac`, `below_min_weight`, `above_max_error_inflation`, `below_warm_rows`, `ill_conditioned`, `unstable_rate`, `not_identified`, `scale_ratio_moved`, `not_separated`, `level_beyond_sample`, `feature_negative`, `target_not_positive`, `not_converged`, `above_max_state_bytes`, `outside_link_range`, `on_bound`, `level_collapsed`, `inherited_label_window`, `feature_not_a_category` or `series_fitted_exactly`. The first three are the bank's own gates, in their precedence, and the first that applies is named; the rest are the model's own reason for its null, named where no gate withheld the row. `below_warm_rows` is the model's own warm-up, the rows `kmeans`, `hmm` and `bocpd` hold to seed themselves from, the rows `garch` buffers for a target's start before its first try, the rows a `holt` heuristic start holds, in a `kalman` fit standardized with no intercept, the rows before any of a target's coefficients is sized, and the rows before `deco`'s standardizer holds more than five effective rows, while it has no level, and a `knn_regressor` or `knn_classifier` window holding fewer rows with the target than `n_neighbors`. `ill_conditioned` is an `ewridge` fit whose normal equations are too nearly singular to solve as given, and either stay so with a thousandth of each column's variance added or show the fit so made to be over a tenth of a standard error from least squares, which columns with an exact dependence do not, or a `krls` prediction whose kernel system is past the same limit: kernel values that dwarf the ridge over nearly dependent rows, as a linear or polynomial kernel on unscaled features gives. It is also a `gmm` whose covariance with `reg_covar` no longer factorizes, so no row can be scored: it starts over from that row. `unstable_rate` is an `sgd` target whose learning rate is past its stability bound: its recent steps' gains have a mean square above twice their mean, so each step grows its own row's residual and the fit diverges. `above_max_error_inflation` on an `ewridge` row under `window_size` also names a row its fit's rows do not identify: off the span they leave open, which its own leverage reads, however much weight came before it: the gate reads that leverage at `max_error_inflation`, at or below the limit at which the model itself withholds the row, so the gate's reason is the one named. `not_identified` is a `krls` stream while opening feature scales warm up (when `gamma` is unset), before the first learned row, or on an empty clock window, a `knn_regressor` radial basis system through neighbors at one point with no smoothing, which has no single solution, a `multinomial` or `ordinal` fit before its start's first batch fit, or at a row where its probabilities' expected excess log loss is above `max_se² / 8` nats, a `garch` start whose rows do not yet tell its variance process from a constant variance, or do not yet localize its parameters inside their ranges, so it buffers more, or a `garch` fit under a decay whose decayed evidence no longer localizes its parameters (its steps go on), a `hawkes` fit its events do not identify, a `tobit` start whose rows do not identify its likelihood, as rows all at one fixed limit, which do not tell the intercept from the limit, a `dynamic_factor` start whose rows are too few to span the series, or whose fit is on trial: its predictions of the rows after it have not yet beaten each series' own mean and variance, as on independent series they never do, a `kalman` under the `inverse` or `power` link whose fit gives no mean at the row's features, its index there 0 or below (the row still teaches it), or a `glm` under the log or logit link beside an intercept whose target's level its rows do not yet identify: the targets' mean, on the log scale (the log-odds for the binomial), has a standard error above `max_se` while a refit is pending (or above 1/4 with no refit or after a given-up refit), as while every target so far is 0; or a row immediately after a step cut by the waiting recursion's step cap of 1 while a refit is pending; or a standardized `glm` under the log or logit link before any positive target weight is seen or at a row where the error of its prediction on the link's scale, read as `φ s²` with `s² = u (ρ x̃'A x̃ + (1 − ρ) x̃'APA x̃)` (`A = (G + P)⁻¹`, the penalty's prior whole under decay; `u` the weights' own mean, `Σw²/Σw` with each decay squared, 1 at weights of 1, so a factor on every weight moves no reading; `φ` 1 for the Poisson and the binomial; for the Gamma and the Tweedie the family's estimate from the rows' unit deviances at its upper bound, over a floor of Pearson's), exceeds `max_se` squared, or that moves a feature with no spread over the target's rows (such as an early row far outside the feature spread seen so far; the row still teaches it). `scale_ratio_moved` is a `corrchange` span past its critical value whose two columns' scale ratio moved inside it, so its `flag` is null. `not_separated` is a `pca` component the data does not yet tell apart from a neighbor: the gap between their two variances is not past its sampling error, and its loadings and score are null. `level_beyond_sample` is a `tdigest` or `ddsketch` level past what the rows before it identify, `1/(n + 1)` or `n/(n + 1)` of `n` rows. `feature_negative` is a `garch` row under GARCH or GJR with an input below 0, which its variance equation cannot read: the row reports nothing and is learned as a row of weight 0; and an `ew_class` row under `likelihood="multinomial"` or `"complement"` with a count below 0, refused the same way. `feature_not_a_category` is an `ew_class` row under `likelihood="categorical"` with a feature that is not a whole number from 0 to its `n_categories` less 1, refused the same way. `series_fitted_exactly` is a `dynamic_factor` start whose fit leaves one series four residual degrees of freedom or fewer, or whose rows are enough to span the series and do not: a total beside its parts, a copy of another series, or more factors than the panel has (leave the total or the copy out, or give fewer factors). `target_not_positive` alone names a row whose prediction stands: a multiplicative `holt` season's row whose target, or the level or seasonal factor its update would make, is 0 or below, which is predicted and not learned. `outside_link_range` is a `glm` fit whose link gives no mean at the row (or a `tobit` row whose limits cross), the inverse and power links at `η ≤ 0` and the log link past its clip of `±30`, where its mean would read `e^±30` whatever the fit says (divide the target by a power of ten). `not_converged` is a start (`gmm`, `garch`, `dcc`, `sarima`, `dynamic_factor`, `tobit`) whose fit is not yet at its optimum, so it buffers more rows; `above_max_state_bytes` a start's buffer at its `max_state_bytes` with no start; `on_bound` a `sarima` start on a stationarity or invertibility bound (difference the series, or add a constant feature for its mean), or a `dynamic_factor` start whose factors' VAR is not stable (give fewer lags); `level_collapsed` a `ddsketch` level read from the bucket its sketch merged its smallest magnitudes into at `max_state_bytes`, or whose tail takes in its weight. `inherited_label_window` is the bank's own as well, named before every other: a `label_clock` spec with a `window_size`, in a bank loaded from a file an earlier version saved, whose window still holds rows that version kept by their label time; every field that reads the window is null until they have left it, and from then on the window holds what a fresh run's does. `sigma`, and what reads it (`zscore`, `se_coef`, the conformal interval's bounds, `conformal_p`), stay null, with the reason named, for up to a window more, until the errors of the predictions served from such a window have left the residual spread's window too; the prediction stands on those rows | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit, as one flat list written after the row is learned: a regression's coefficients, or what a model that is not a regression keeps in their place, such as its centers or state means. Its builder's docstring lays the list out. A model that solves on a schedule (`solve_every`) shows its latest solve. The entries of a target or class with no fit yet are null: a target no solve has fit, a `holt` target not yet observed, an `ew_class` class not yet seen. `hmm` writes zeros, not nulls, on its seeding rows before the last. `ewridge` does not run a solve that comes due while its weight is too far below the floor for any row to read it before the next one, so there it shows the last fit solved. Under an `embargo`, learning the row waits for the delay, so `coef` is written after the rows this row releases, and is the fit the next row is predicted with only when the next row releases none | on every row but those `coef_every` or `max_rows_between_coefs` fills, which with neither are each group's last row not skipped in each chunk; on an `ill_conditioned` row; and before the model has anything to report, such as a first solve | the row's known time |

## What is not listed

The optional outputs are left out of the tables: the `emit_*` switches (all
but `emit_clocks` and `huber`'s `emit_huber_scale`, whose fields are listed),
`conformal`, `resid_quantiles`, and the options that add or rename a model's
fields, such as `ew_cov`'s `stats`. Each optional output is shown where
the docs set it:

| the switch | where the docs show it |
|---|---|
| the diagnostics: `emit_sigma`, `emit_zscore`, `emit_selected`, `emit_averaged`, `emit_drift`, `emit_metrics` (boolean or list of score names, with `metric_quantiles`), `emit_autocorr`, `resid_quantiles`, `conformal` (scalar or list of levels, with `conformal_symmetric`), `emit_conformal_p`, `emit_calibration`, `emit_spiegelhalter` (logistic models), `emit_breaks`, `emit_specification`, `emit_arch_lm`, `emit_white`, `emit_tails`, `emit_influence`, `emit_cooks_distance` and `emit_dfbetas` (`ewridge`'s, `rls`'s and `kalman`'s), `emit_feature_health`, and `feature_ks_window_rows` / `feature_ks_recent_rows` or their clock form `feature_ks_window_size` / `feature_ks_recent_span` (not `holt`'s, which has no features) | [Is the model working?](DIAGNOSTICS.md), for the models that predict a target. `emit_metrics`' `hit_rate_<t>` is null throughout on an `sgd` fit with `loss="poisson"`, whose rate and count have no sign to hit. The clock form adds `ks_n_ref` and `ks_n_recent` (`i64`, one pair an instance): the rows in the reference and the recent sample the row's `ks_p_<feature>` is read from, before the row; `ks_stat_<feature>` and `ks_p_<feature>` are null only where one of them is 0 |
| `emit_error_inflation` (`ewridge`'s, `rls`'s, `kalman`'s, `glm`'s and `tobit`'s) and `emit_se_coef` (`ewridge`'s, `rls`'s and `kalman`'s) | [Warm-up gates](MODELS.md#warm-up-gates) |
| `emit_robust_se` (with optional `robust_se_types`, `"hc0"` and `"hc2"`), `ewridge`'s, `rls`'s and `huber`'s | [Can its t be trusted?](DIAGNOSTICS.md#can-its-t-be-trusted) |
| `emit_clocks`, every model's | [Learn targets known late](how-to/learn-targets-known-late.md#check-that-it-worked), and the table of its two fields after this one |
| `emit_target_weight`, every model's with a target: `weight_sum_<t>`, the weight `<t>`'s `min_weight` reads, beside `weight_sum` | [Warm-up gates](MODELS.md#warm-up-gates) |
| `emit_se_eta`, `glm`'s: `se_eta_<t>`, the standard error of the link-scale prediction its gate reads at the row and holds to `max_se` (a row `se_gate="probability"` serves past the limit reads above it) | [`glm`'s table](#glm), and its [entry](models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) |
| `emit_huber_scale`, `huber`'s: `huber_scale_<t>`, the scale each row's cut is drawn in | [`huber`'s table](#huber), and its [entry](models/regression.md#huber--robust-regression) |
| `emit_loglik` and `emit_mahal`, `kalman`'s: `loglik_<t>` and `mahal_<t>`, each target's out-of-sample Gaussian innovation log-likelihood and Mahalanobis distance | [`kalman`'s table](#kalman), and its [entry](models/regression.md#kalman--random-walk-β-dynamic-linear-model) |
| `leaf_interval`, `hoeffding_tree_regressor`'s: `leaf_lo_<t>` and `leaf_hi_<t>` (`leaf_lo_c<lvl>_<t>`, `leaf_hi_c<lvl>_<t>` for a list of levels), the interval about the prediction from each leaf's residual sketch (`leaf_interval_kind="quantile"`, the default) or locally scaled normalized conformal calibration (`leaf_interval_kind="conformal"`), null beside a null prediction, while a leaf sketch is empty, or while the leaf scale is undefined or the conformal window is too short | its [entry](models/forecasting-and-trees.md#leaf-intervals) |
| `emit_n_replaced`, `arf_*`'s, `hat_*`'s, `hoeffding_tree_*`'s (under `alternate_share`) and the online bagging and boosting wrappers': `n_replaced` (`n_replaced_<t>` per target on `arf_regressor`, `hat_regressor` and `hoeffding_tree_regressor`), the trees, subtrees or members replaced on a drift before the row; `emit_n_dropped`, `amrules`': `n_dropped_<t>`, the rules dropped | the [`arf_classifier`](#arf_classifier), [`arf_regressor`](#arf_regressor), [`hat_classifier`](#hat_classifier), [`hat_regressor`](#hat_regressor), [`hoeffding_tree_classifier`](#hoeffding_tree_classifier), [`hoeffding_tree_regressor`](#hoeffding_tree_regressor), [`online_bagging_classifier`](#online_bagging_classifier), [`online_bagging_regressor`](#online_bagging_regressor), [`online_boosting_classifier`](#online_boosting_classifier) and [`amrules`](#amrules) tables |
| `emit_n_atoms`, `krls`'s: `n_atoms`, the dictionary or window size before the row | [`krls`'s table](#krls), and its [entry](models/forecasting-and-trees.md#krls--online-kernel-regression) |
| `ew_cov`'s extra `stats`, its `lags` (`lag_corr_l<l>_<a>_<b>`), `pca` (`pc<j>_*`) and `mahal_quantiles` (`mahal_q<p>`) | its own [section](models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) and its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_cov) |
| `seqtest`'s `a` and `b`, which replace its four fields with `log_e_a_<t>`, `log_e_b_<t>`, `wins_a_<t>` and `wins_b_<t>` | its own [section](models/regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting) and its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.seqtest) |
| `deco`'s named blocks, which turn `u` and `rho` into one field per block and pair of blocks | its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.deco) |

`emit_clocks` is the one switch every model takes, and it adds three fields:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `scored_clock` | `clock` | the clock the row was predicted at, in the clock column's own type; with no clock, the row's index in its group | never | its row |
| `learned_clock` | `clock` | the clock of the newest row the model had learned from at a positive weight when this row was predicted, in the same type: under an `embargo`, at least the delay behind `scored_clock` | before the first row learned, and after a reset | its row |
| `known_clock` | `clock` | the clock from which the row's target may be used, in the same type: `scored_clock` with no delay, plus the `embargo` under one, or the row's `label_clock` value; on a temporal clock, rounded up to the column's unit | on a formula target, which is known from rows after its own, and on `predict` | its row |


## `ewridge`

The fields of `rp.spec.ewridge("m", targets=["y"], features=["x0"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), on an `ill_conditioned` row, and before the model has anything to report | the row's known time |
| `support_coef` | `list[f64]` | on `coef`'s rows, each coefficient's data share `1 - ridge * (S^-1)_jj`, with `S` the system the solve inverts, laid out like `coef` (omitted on bounded or fixed-sum `ewridge`) | where `coef` is, and in the intercept's place, which is not a share | the row's known time |

Under `evidence=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_std_y` | `f64` | the predictive standard deviation for `<t>` from empirical-Bayes evidence maximization, computed from the state **before** this row | where `pred_<t>` is | its row |

## `rls`

The fields of `rp.spec.rls("m", targets=["y"], features=["x0"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

## `lasso`

The fields of `rp.spec.lasso("m", targets=["y"], features=["x0"], half_life=50.0, penalties=[0.1, 0.0])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y__p0.1` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y__p0.1` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `pred_y__p0` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y__p0` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |
| `penalty_selected_y` | `f64` | the penalty of the grid point in force for `<t>` before this row, the one with the lowest EW out-of-sample error of the predictions served (under a delay, each row is scored with those when its label is learned) | never: it is written while the predictions are withheld too | its row |

## `kalman`

The fields of `rp.spec.kalman("m", targets=["y"], features=["x0"], half_life=50.0, coef_half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row (on the target's scale under EKF or UKF) | while withheld, on a target's first row (which has nothing to predict from), and under `"inverse"` or `"power"` link where the prior index is not positive | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

Under `smooth_lag=5, emit_smoothed_se=True, emit_loglik=True, emit_mahal=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `smoothed_coef` | `list[f64]` | on the row that completes `smooth_lag` observations of a target after an earlier one, the coefficients at that earlier observation estimated from every row up to this one, laid out like `coef`; null in a target's place where the row completed no lag of it, where `min_weight` withheld the described row, and for a coefficient not yet sized; `list[list[f64]]` under `embargo` or a formula target, one inner list per emitting release. Under `smooth_span`, each target `<t>` instead gets its own `smoothed_coef_<t>` (`list[list[f64]]` on every row): one inner list of `<t>`'s `k` coefficients per observation whose span this row closes, given every row learned before the clock was `smooth_span` past it, read before this row (with no padding for other targets, null where withheld or unsized) | on every row that completes no target's lag, or under `smooth_span` closes no span | the row's known time |
| `smoothed_se_coef` | `list[f64]` | the standard errors of `smoothed_coef`, laid out like it (`list[list[f64]]` under `embargo` or a formula target; under `smooth_span`, per-target `smoothed_se_coef_<t>`) | where `smoothed_coef` is | the row's known time |
| `smoothed_for_y` | `clock` | the clock of the row `<t>`'s smoothed value describes, in the clock column's own type; with no clock, the row's index in its group; `list[clock]` parallel to `smoothed_coef` under `embargo` or a formula target (null in an element of another target's value), or parallel to `smoothed_coef_<t>` under `smooth_span` (holding only `<t>`'s own closed observations) | on every row that completes no lag of `<t>` | the row's known time |
| `loglik_y` | `f64` | out-of-sample Gaussian innovation log-likelihood of `<t>`, read before this row's update | while withheld; on a zero-weight row; where `<t>` is null or a formula target; on a diffuse intercept's first observation; while `P` is unsized; and before `<t>` has a positive pre-row noise variance (without `obs_var`) | the row's known time |
| `mahal_y` | `f64` | out-of-sample innovation Mahalanobis distance `abs(nu) / sqrt(S)` of `<t>`, read before this row's update | where `loglik_<t>` is | the row's known time |

## `huber`

The fields of `rp.spec.huber("m", targets=["y"], features=["x0"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |
| `support_coef` | `list[f64]` | on `coef`'s rows, each coefficient's data share `1 - ridge * (S^-1)_jj`, with `S` the system the solve inverts, laid out like `coef` (omitted on bounded or fixed-sum `ewridge`) | where `coef` is, and in the intercept's place, which is not a share | the row's known time |

Under `emit_huber_scale=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `huber_scale_y` | `f64` | the scale the row's cut for `<t>` is drawn in | until the target has a scale above 0 | its row |

## `quantile`

The fields of `rp.spec.quantile("m", targets=["y"], features=["x0"], half_life=50.0, quantile=0.5)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |
| `support_coef` | `list[f64]` | on `coef`'s rows, each coefficient's data share `1 - ridge * (S^-1)_jj`, with `S` the system the solve inverts, laid out like `coef` (omitted on bounded or fixed-sum `ewridge`) | where `coef` is, and in the intercept's place, which is not a share | the row's known time |

## `expectile`

The fields of `rp.spec.expectile("m", targets=["y"], features=["x0"], half_life=50.0, expectile=0.8)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

## `sgd`

The fields of `rp.spec.sgd("m", targets=["y"], features=["x0"], half_life=50.0, learning_rate=0.01)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

## `fm`

The fields of `rp.spec.fm("m", targets=["y"], features=["x0"], half_life=50.0, n_factors=3)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

## `pa`

The fields of `rp.spec.pa("m", targets=["y"], features=["x0"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

## `ftrl`

The fields of `rp.spec.ftrl("m", targets=["y"], features=["x0"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

## `glm`

The fields of `rp.spec.glm("m", targets=["y"], features=["x0"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

Under `emit_se_eta=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `se_eta_y` | `f64` | the standard error of `<t>`'s prediction on the link's scale that `glm`'s gate reads at the row, on the link's scale, computed from the state **before** this row | where `pred_<t>` is, and while the target's level waits | its row |

## `tobit`

The fields of `rp.spec.tobit("m", targets=["y"], features=["x0"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the mean of `<t>` as recorded, held at its limits: the latent mean with the mass past each limit moved onto the limit, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null, as for every model; a `tobit` start's own: `below_warm_rows` while a target's buffer has fewer learned rows than unknowns, `not_identified` while its rows do not identify the likelihood (its information matrix has no Cholesky factor at the fit, as for rows all at one fixed limit), `not_converged` while its Newton passes do not reach the optimum (as for exact rows on a line, whose noise goes to 0), and `above_max_state_bytes` for a buffer at its `max_state_bytes` with no start; then `above_max_error_inflation` while the fit's estimation error inflates the row's past `max_error_inflation`, and `outside_link_range` on a row whose lower limit is at or above its upper, which has no censored mean | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |
| `latent_mean_y` | `f64` | the mean of the latent `<t>` before its limits, `x'beta` and the offset, of which `pred_<t>` is the mean as recorded, computed from the state **before** this row | where `pred_<t>` is | its row |
| `p_censored_y` | `f64` | the probability that `<t>` is recorded at a limit, at or below the lower or at or above the upper, computed from the state **before** this row | where `pred_<t>` is, and on a row whose lower limit is at or above its upper | its row |

## `isotonic`

The fields of `rp.spec.isotonic("m", targets=["y"], features=["x0"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `holt`

The fields of `rp.spec.holt("m", targets=["y"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld, and on a target's first observation, which has nothing to predict from | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

Under `forecast_spans=[5.0]`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `forecast_h5_y` | `f64` | the prediction of `<t>` a span `Δ` of the clock past this row, horizon `<h>` of `forecast_spans`, from the rows before it, a regression's at this row's features held; at `Δ = 0` it is `pred_<t>` | where `pred_<t>` is | its row |
| `forecast_sum_h5_y` | `f64` | the integral of that prediction over the span from this row | where `pred_<t>` is | its row |

## `ar`

The fields of `rp.spec.ar("m", targets=["y"], features=["x0"], half_life=50.0, lags=2)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

## `sarima`

The fields of `rp.spec.sarima("m", targets=["y"], features=["x0"], order=(1, 0, 0))`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null, as for every model; a `sarima` start's own: `not_converged` (a start whose fit did not reach its optimum), `above_max_state_bytes` (a buffer at its share of `max_state_bytes` below the count a start needs) and `on_bound` (a start on a stationarity or invertibility bound, or a factor of one coefficient within two standard errors of it, a unit root: difference the series, or add a constant feature for its mean). `below_warm_rows` while buffering or with a lag not in hand, `not_identified` for a standard error past `max_se`, features the rows cannot tell apart, or a factor pair the rows do not support. A start is tried on the rows its buffer holds, at most its share of `max_state_bytes`, and under a `half_life` Kish's count stays near `2.9` half-lives: a fit those rows cannot place to `max_se` stays `not_identified` however long the stream, so leave out one of two near-equal features, or increase `max_se` or `max_state_bytes` | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

## `vector_ar`

The fields of `rp.spec.vector_ar("m", targets=["y"], features=["x0"], half_life=50.0, lags=1)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

Under `lags=2, select="bic"`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `order` | `i64` | the lag order `select` chose at the last solve before this row | while withheld, and while the fit is not identified (`not_identified`) | its row |

## `krls`

The fields of `rp.spec.krls("m", targets=["y"], features=["x0"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld, while opening feature scales warm up when `gamma` is unset, before the first learned row, and under `window_size` when every learned row has aged out of the window (`not_identified`), and where the solve keeps no digit (`ill_conditioned`) | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `emit_n_atoms=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `n_atoms` | `i64` | number of dictionary atoms (or window rows, under a window) in the fit before this row | never | its row |

## `knn_regressor`

The fields of `rp.spec.knn_regressor("m", targets=["y"], features=["x0"], half_life=50.0, window_rows=50)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `hoeffding_tree_regressor`

The fields of `rp.spec.hoeffding_tree_regressor("m", targets=["y"], features=["x0"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `alternate_share=0.25, emit_n_replaced=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `n_replaced_y` | `i64` | `<t>`'s trees (`arf_regressor`) or subtrees replaced by their alternates (`hat_regressor`, `hoeffding_tree_regressor`) on a drift before this row | never | its row |

## `amf_regressor`

The fields of `rp.spec.amf_regressor("m", targets=["y"], features=["x0"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `hat_regressor`

The fields of `rp.spec.hat_regressor("m", targets=["y"], features=["x0"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `emit_n_replaced=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `n_replaced_y` | `i64` | `<t>`'s trees (`arf_regressor`) or subtrees replaced by their alternates (`hat_regressor`, `hoeffding_tree_regressor`) on a drift before this row | never | its row |

## `sgt_regressor`

The fields of `rp.spec.sgt_regressor("m", targets=["y"], features=["x0"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `amrules`

The fields of `rp.spec.amrules("m", targets=["y"], features=["x0"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `emit_n_dropped=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `n_dropped_y` | `i64` | `<t>`'s rules dropped on a drift before this row, the default rule among them | never | its row |

## `arf_regressor`

The fields of `rp.spec.arf_regressor("m", targets=["y"], features=["x0"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `emit_n_replaced=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `n_replaced_y` | `i64` | `<t>`'s trees (`arf_regressor`) or subtrees replaced by their alternates (`hat_regressor`, `hoeffding_tree_regressor`) on a drift before this row | never | its row |

## `dynamic_factor`

The fields of `rp.spec.dynamic_factor("m", targets=["y", "x0", "x1"], n_factors=1)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `pred_x0` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_x0` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `pred_x1` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_x1` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `factor0` | `f64` | the post-target filtered value of common factor `<j>` after observing the row's target columns (including in `ModelBank.predict(df)` without mutating state when target columns are present), or the one-step-ahead pre-target factor when target columns are omitted in `ModelBank.predict(df)` or all targets on the row are null; an estimated factor is measured from its own weighted mean over the learned rows, which moves a little each row | while withheld | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

Under `smooth_lag=5`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `smoothed_factor0` | `f64` | the fixed-lag smoothed value of common factor `<j>` at `smooth_lag` learned rows earlier, given every row up to this one | while withheld, until `smooth_lag` learned rows have followed the start or a break, on rows of weight 0, and during `predict` | the row's known time |
| `smoothed_for` | `clock` | the clock of the row `smoothed_factor<j>` describes, in the clock column's own type; with no clock, the row's index in its group | where `smoothed_factor<j>` is | the row's known time |

## `online_bagging_regressor`

The fields of `rp.spec.online_bagging_regressor("m", targets=["y"], features=["x0"], base={"type": "hoeffding_tree_regressor"}, n_models=3)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | the prediction for `<t>`, computed from the state **before** this row | while withheld | its row |
| `resid_y` | `f64` | `y - pred` for `<t>` | while withheld; where the target is null; on every row of a target that is a formula target, whose value is not known at its row; and on a row of a `tobit` bracket whose ends, held to the limits, do not meet | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `emit_n_replaced=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `n_replaced` | `i64` | the trees (`arf_classifier`), subtrees replaced by their alternates (`hat_classifier`, `hoeffding_tree_classifier`) or members (the online bagging and boosting wrappers) replaced on a drift before this row | never | its row |

## `ew_cov`

The fields of `rp.spec.ew_cov("m", features=["x0", "x1"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `mean_x0` | `f64` | EW mean of `<f>` | while withheld | its row |
| `mean_x1` | `f64` | EW mean of `<f>` | while withheld | its row |
| `std_x0` | `f64` | EW standard deviation of `<f>`, the square root of its EW variance | while withheld | its row |
| `std_x1` | `f64` | EW standard deviation of `<f>`, the square root of its EW variance | while withheld | its row |
| `corr_x0_x1` | `f64` | EW correlation of the pair | while withheld, and where either column's EW variance is 0 | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `pca`

The fields of `rp.spec.pca("m", features=["x0", "y"], half_life=50.0, n_components=1)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pc0_var` | `f64` | the variance along component `<j>`, from 0: its eigenvalue, times Bessel's correction at Kish's effective size | while withheld, until Kish's effective size passes `<j> + 1`, and under `oja` while its rate has not found the component (`not_separated`) | its row |
| `pc0_share` | `f64` | component `<j>`'s share of the total variance, the sum of the columns' variances | while withheld, until Kish's effective size passes `<j> + 1`, and under `oja` while its rate has not found the component (`not_separated`) | its row |
| `pc0_loading_x0` | `f64` | component `<j>`'s unit loading on feature `<f>` | while `pc<j>_var` is, and while the component is not told apart from the one above it or below it (`not_separated`) | its row |
| `pc0_loading_y` | `f64` | component `<j>`'s unit loading on feature `<f>` | while `pc<j>_var` is, and while the component is not told apart from the one above it or below it (`not_separated`) | its row |
| `pc0_score` | `f64` | the row's coordinate along component `<j>`, `e_j . (x - m)`, on the mean and the component before this row | while `pc<j>_var` is, and while the component is not told apart from the one above it or below it (`not_separated`) | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `ewm_moments`

The fields of `rp.spec.ewm_moments("m", features=["x0"], half_life=50.0, terms={"var": {"x0": 2}})`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `var` | `f64` | a term of `terms`, under the name it is given there, in the order `terms` gives them: the central, raw or standardized moment or the cumulant `kind` names, of the rows before this one | while withheld; where the term is not defined: no weight or no lagged pair yet, a standardized term of a leg with no spread, an unbiased form whose denominator keeps no digit (one row carrying all the weight), or a value past a double's range | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `emit_se=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `se_var` | `f64` | the term's delta-method standard error at Kish's effective number of rows, for rows drawn independently (on a serially dependent stream it is too small: by `sqrt((1 + φ)/(1 − φ))` for an AR(1)'s mean), after every term and in the same order | where its term is null, and where the error keeps no digit | its row |

## `marginal`

`marginal` writes nothing per row but `weight_sum`. Its product is the state, and `ModelBank.marginal()` reads the pairs from it.

The fields of `rp.spec.marginal("m", targets=["y"], features=["x0"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |

## `deco`

The fields of `rp.spec.deco("m", features=["x0", "x1"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `u` | `f64` | the equicorrelation this row alone implies (Engle and Kelly's eq. 20, from the standardized row; biased toward 0) | while withheld, where fewer than two of the block's columns have a positive variance before the row, and where every standardized value is 0 | its row |
| `rho` | `f64` | the block's equicorrelation level: the ratio of the weighted means of `u`'s numerator and denominator | while withheld, and until the row after the first one the standardizer is warm for | its row |
| `loglik` | `f64` | log predictive density of the row, under the model as it stood before the row | while withheld, where any column has no positive variance before the row, and where the levels hold no correlation matrix the density can be solved for | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | its row |

## `rcov`

`rcov` writes nothing per row but `weight_sum`, unless `spot_bandwidth` asks for a covariance at each row. A block's estimate is in the row `ModelBank.closed_groups()` gives when a group closes (`group_close`). That row's `rcov_psd_repaired` is null where the repair could not run: on an estimate with an entry that is not finite, or where its eigendecomposition failed.

The fields of `rp.spec.rcov("m", features=["x0", "x1"], group="g", group_close="monotone", block_rows=100)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |

Under `spot_bandwidth=100`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `spot_cov_x0_x0` | `f64` | the covariance per unit of clock of the returns of `<a>` and `<b>` at this row, over the rows before it, each weighted by the exponential kernel of `spot_bandwidth`; `<a>` with itself is a variance. The upper triangle, row by row | while withheld, which includes the rows whose returns do not identify the matrix (`not_identified`): before a second learned row, and while too few of them carry the kernel's weight, at the start or after a long gap | its row |
| `spot_cov_x0_x1` | `f64` | the covariance per unit of clock of the returns of `<a>` and `<b>` at this row, over the rows before it, each weighted by the exponential kernel of `spot_bandwidth`; `<a>` with itself is a variance. The upper triangle, row by row | while withheld, which includes the rows whose returns do not identify the matrix (`not_identified`): before a second learned row, and while too few of them carry the kernel's weight, at the start or after a long gap | its row |
| `spot_cov_x1_x1` | `f64` | the covariance per unit of clock of the returns of `<a>` and `<b>` at this row, over the rows before it, each weighted by the exponential kernel of `spot_bandwidth`; `<a>` with itself is a variance. The upper triangle, row by row | while withheld, which includes the rows whose returns do not identify the matrix (`not_identified`): before a second learned row, and while too few of them carry the kernel's weight, at the start or after a long gap | its row |
| `spot_psd_repaired` | `bool` | whether the matrix had a negative eigenvalue, set to 0 here and in every `spot_cov` field of the row (`spot_kind="lag1"` under `psd=True` only) | where the fields it describes are, and where the repair could not run: on a matrix with an entry that is not finite | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `audit`

`audit` writes nothing per row by default but `weight_sum`, the rows before this one (setting `distinct_precision` adds one `approx_n_unique_<col>` field per audited column). Its main product is the state, and `ModelBank.audit()` reads what it counted from it.

The fields of `rp.spec.audit("m", columns=["x0", "x1"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |

Under `distinct_precision=12`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `approx_n_unique_x0` | `i64` | estimated number of distinct usable values of `<f>` before this row, rounded (over the `W` rows before it under `distinct_window_rows = W`, or the rows less than `W` clock units before it on the clock column's own values under `distinct_window_size = W`), from its HyperLogLog++ sketch | never: 0 before the first usable value | its row |
| `approx_n_unique_x1` | `i64` | estimated number of distinct usable values of `<f>` before this row, rounded (over the `W` rows before it under `distinct_window_rows = W`, or the rows less than `W` clock units before it on the clock column's own values under `distinct_window_size = W`), from its HyperLogLog++ sketch | never: 0 before the first usable value | its row |

## `spectral`

The fields of `rp.spec.spectral("m", targets=["y"], half_life=50.0, periods=[8.0, 3.0])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `power_p0_y` | `f64` | the power of `<t>` at the `k`-th period, scipy's periodogram of the rows before this one with the decay's amplitudes as the window | while withheld, and before the target's first row | its row |
| `power_p1_y` | `f64` | the power of `<t>` at the `k`-th period, scipy's periodogram of the rows before this one with the decay's amplitudes as the window | while withheld, and before the target's first row | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `dependence`

The fields of `rp.spec.dependence("m", targets=["y"], features=["x0"], half_life=50.0, bins=6, bin_warm_rows=12)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `mi_mm_x0_y` | `f64` | Miller-Madow bias-corrected mutual information in nats between `<f>` and `<t>`, read before this row (unclamped; a negative value means no dependence found) | while withheld (which includes the rows held to learn bin edges under `bin_warm_rows` or `bin_warm_span`), before `<t>` has any positive-weight row, and while either column's weight in the table sits in one bin, where MI is 0 by construction | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `measures=["mi", "mi_mm", "spearman", "kendall", "xi"], window_rows=50`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `mi_x0_y` | `f64` | plug-in binned mutual information in nats between `<f>` and `<t>`, read before this row | where `mi_mm_<f>_<t>` is | its row |
| `spearman_x0_y` | `f64` | Spearman rank correlation between `<f>` and `<t>` over the active window before this row | while withheld, while the window holds fewer than 2 rows of `<t>`, and when `<f>` or `<t>` is constant inside the window | its row |
| `kendall_x0_y` | `f64` | Kendall's tau-b rank correlation between `<f>` and `<t>` over the active window before this row | while withheld, while the window holds fewer than 2 rows of `<t>`, and when `<f>` or `<t>` is constant inside the window | its row |
| `xi_x0_y` | `f64` | Chatterjee's xi dependence coefficient of `<t>` on `<f>` over the active window before this row | while withheld, while the window holds fewer than 2 rows of `<t>`, and when `<t>` is constant inside the window | its row |

## `garch`

The fields of `rp.spec.garch("m", targets=["y"], warm_rows=50, forecast_rows=[5])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `var_y` | `f64` | the variance of `<t>` on this row given the rows before it, read before the row is learned | while withheld, and before the target's start is fitted | its row |
| `zscore_y` | `f64` | `<t>` over the square root of its variance on this row | where the variance is null, and where `<t>` is | the row's known time |
| `var_h5_y` | `f64` | the variance of `<t>` `h - 1` rows past this one, horizon `h` of `forecast_rows`, from the same rows, each input past the row held at its weighted mean over the rows learned; horizon 1 is `var_<t>` | where the variance is null | its row |
| `var_sum_h5_y` | `f64` | the sum of the variances of `<t>` over the `h` rows from this one, this row's included: the variance of the `h`-row return | where the variance is null | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null, as for every model; a start's own: `not_converged`, a start whose fit is not at its optimum by its Newton decrement, so it buffers more rows | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

## `dcc`

The fields of `rp.spec.dcc("m", targets=["y", "x0"], half_life=50.0, margins="none", alpha=0.05, beta=0.9, warm_rows=50)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `corr_y_x0` | `f64` | the pair's correlation given the rows before this one, from the DCC recursion, read before the row is learned | while withheld, before the correlation's start is fitted, and while a learned start's rows do not identify its recursion (`not_identified`) | its row |
| `loglik` | `f64` | the Gaussian log-density of the row's standardized residuals under that correlation | while withheld, before the correlation's start is fitted, and where any target is | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null, as for every model; a margin's start's own: `not_converged`, a margin's start whose fit is not at its optimum by its Newton decrement, so it buffers more rows | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

Under `margins="garch"`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `var_y` | `f64` | the variance of `<t>` on this row given the rows before it, read before the row is learned | while withheld, and before the target's margin's start is fitted | its row |
| `var_x0` | `f64` | the variance of `<t>` on this row given the rows before it, read before the row is learned | while withheld, and before the target's margin's start is fitted | its row |

## `realized`

The fields of `rp.spec.realized("m", targets=["y"], half_life=50.0, lm_window_rows=30)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `rv_y` | `f64` | the realized variance of `<t>`'s returns before this row, the sum of their squares | while withheld | its row |
| `bv_y` | `f64` | the bipower variation of `<t>`'s returns before this row, which leaves jumps out | while withheld | its row |
| `tv_y` | `f64` | the tripower variation of `<t>`'s returns before this row, which leaves jumps out | while withheld | its row |
| `tq_y` | `f64` | the tripower quarticity of `<t>`'s returns before this row | while withheld | its row |
| `bns_y` | `f64` | Barndorff-Nielsen and Shephard's adjusted ratio test of `<t>`'s returns before this row: a standard normal without jumps, large and positive with them | while withheld, and where `rv_<t>` or `bv_<t>` is 0 | its row |
| `lm_y` | `f64` | Lee and Mykland's statistic of this row's `<t>`: the return over the volatility of the returns before it; `sqrt(2/π)` times it is a standard normal without a jump | while withheld, where the row has no `<t>`, and where the volatility of the returns before it is 0 | the row's known time |
| `lm_jump_y` | `bool` | whether `lm_<t>` is a jump at significance `lm_alpha`, by Lee and Mykland's test, read against Student's t of the products behind the volatility | where `lm_<t>` is, and where the count of returns is 1 or less | the row's known time |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `power_variation`

The fields of `rp.spec.power_variation("m", targets=["y"], half_life=50.0, terms={"rv": {"powers": [2]}, "lrv": {"kernel": "parzen", "bandwidth": 3}})`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `rv_y` | `f64` | the realized variance of `<t>`'s returns before this row, the sum of their squares | while withheld | its row |
| `lrv_y` | `f64` | a term named `lrv`, here a Parzen kernel sum of `<t>`'s returns before this row at a bandwidth of 3: each term's field is named `<term>_<t>` | while withheld | its row |
| `n_kish_y` | `f64` | the count of `<t>`'s returns the terms are of: the returns a window holds, or Kish's effective count of their decayed weights | while withheld | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `dist_fit`

The fields of `rp.spec.dist_fit("m", targets=["y"], half_life=50.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `loc_y` | `f64` | the location of the distribution fitted to `<t>`, from the rows before this one | while withheld, and where `withheld_reason_<t>` names a reason other than `shape_unidentified` or `infinite` | its row |
| `scale_y` | `f64` | the scale of that fit: the normal's standard deviation, the t's scale as `scipy.stats.t` has it, the skewed t's standard deviation, or scipy's scale for the generalized error distribution, Johnson's SU, the normal inverse Gaussian, lognormal (`exp(μ)`), gamma (`mean / a`) and Weibull | where `loc_<t>` is | its row |
| `pit_y` | `f64` | the fit's distribution function at the row's own `<t>`, or mid-PIT `½(F(y - h/2) + F(y + h/2))` when `resolution` is set | while withheld, and where `withheld_reason_<t>` names a reason other than `infinite`, and where `<t>` is | the row's known time |
| `log_score_y` | `f64` | the log of the fit's density at the row's own `<t>`, or the interval log-probability `ln(F(y + h/2) - F(y - h/2))` when `resolution` is set (not comparable with continuous density `log_score_<t>`) | where `pit_<t>` is, and where it is past the float range (`withheld_reason_<t>` is `infinite`) | the row's known time |
| `withheld_reason_y` | `cat` | why `<t>`'s fit reports nothing on this row: `no_weight`, `min_weight` or `degenerate_variance` (a scale of 0); under every likelihood-fitted configuration (`"t"`, `"skewt"`, `"ged"`, `"johnsonsu"`, `"nig"`, `"weibull"`, or any family with `resolution`), `not_converged`, and under the tail/skew families `shape_unidentified`, which leaves `loc_<t>` and `scale_<t>`, then the normal's fit (the mean and standard deviation); and `infinite` where the fit reports but a value of it is past the float range (the t's shortfall at `df_<t>` 1, where its tail has no mean; a quantile at a level so near 0 or 1 that it overflows; a log score so far out on a thin tail or zero-weight score outside positive support that it is below the most negative double), which nulls that value alone; and under `family="nig"`, `level_not_converged` where a quantile level's solve did not meet its tolerance, which nulls that level's quantile and shortfall alone | where `<t>`'s fit reports every value, and while withheld | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `tdigest`

The fields of `rp.spec.tdigest("m", targets=["y"], half_life=50.0, quantiles=[0.05, 0.25, 0.95])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `q0.05_y` | `f64` | the quantile of `<t>` at `<level>` over the rows before this one, read from its digest before the row is added | while withheld, while the rows before it do not identify the level (`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the sketch collapsed at `max_state_bytes` (`level_collapsed`) | its row |
| `q0.25_y` | `f64` | the quantile of `<t>` at `<level>` over the rows before this one, read from its digest before the row is added | while withheld, while the rows before it do not identify the level (`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the sketch collapsed at `max_state_bytes` (`level_collapsed`) | its row |
| `q0.95_y` | `f64` | the quantile of `<t>` at `<level>` over the rows before this one, read from its digest before the row is added | while withheld, while the rows before it do not identify the level (`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the sketch collapsed at `max_state_bytes` (`level_collapsed`) | its row |
| `es0.05_y` | `f64` | the mean of `<t>` past `q<level>_<t>` (expected shortfall) over the same rows, from the same sketch: the lower tail at a level below 0.5, the upper at or above it (the median's, by that convention) | while withheld, while the rows before it do not identify the level (`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the sketch collapsed at `max_state_bytes` (`level_collapsed`) | its row |
| `es0.25_y` | `f64` | the mean of `<t>` past `q<level>_<t>` (expected shortfall) over the same rows, from the same sketch: the lower tail at a level below 0.5, the upper at or above it (the median's, by that convention) | while withheld, while the rows before it do not identify the level (`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the sketch collapsed at `max_state_bytes` (`level_collapsed`) | its row |
| `es0.95_y` | `f64` | the mean of `<t>` past `q<level>_<t>` (expected shortfall) over the same rows, from the same sketch: the lower tail at a level below 0.5, the upper at or above it (the median's, by that convention) | while withheld, while the rows before it do not identify the level (`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the sketch collapsed at `max_state_bytes` (`level_collapsed`) | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `ddsketch`

The fields of `rp.spec.ddsketch("m", targets=["y"], half_life=50.0, quantiles=[0.05, 0.25, 0.95])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `q0.05_y` | `f64` | the quantile of `<t>` at `<level>` over the rows before this one (a window's, under a window), read from its sketch before the row is added | while withheld, while the rows before it do not identify the level (`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the sketch collapsed at `max_state_bytes` (`level_collapsed`) | its row |
| `q0.25_y` | `f64` | the quantile of `<t>` at `<level>` over the rows before this one (a window's, under a window), read from its sketch before the row is added | while withheld, while the rows before it do not identify the level (`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the sketch collapsed at `max_state_bytes` (`level_collapsed`) | its row |
| `q0.95_y` | `f64` | the quantile of `<t>` at `<level>` over the rows before this one (a window's, under a window), read from its sketch before the row is added | while withheld, while the rows before it do not identify the level (`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the sketch collapsed at `max_state_bytes` (`level_collapsed`) | its row |
| `es0.05_y` | `f64` | the mean of `<t>` past `q<level>_<t>` (expected shortfall) over the same rows, from the same sketch: the lower tail at a level below 0.5, the upper at or above it (the median's, by that convention) | while withheld, while the rows before it do not identify the level (`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the sketch collapsed at `max_state_bytes` (`level_collapsed`) | its row |
| `es0.25_y` | `f64` | the mean of `<t>` past `q<level>_<t>` (expected shortfall) over the same rows, from the same sketch: the lower tail at a level below 0.5, the upper at or above it (the median's, by that convention) | while withheld, while the rows before it do not identify the level (`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the sketch collapsed at `max_state_bytes` (`level_collapsed`) | its row |
| `es0.95_y` | `f64` | the mean of `<t>` past `q<level>_<t>` (expected shortfall) over the same rows, from the same sketch: the lower tail at a level below 0.5, the upper at or above it (the median's, by that convention) | while withheld, while the rows before it do not identify the level (`level_beyond_sample`), and in a `ddsketch` while it is read from the bucket the sketch collapsed at `max_state_bytes` (`level_collapsed`) | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `kmeans`

The fields of `rp.spec.kmeans("m", features=["x0", "x1"], half_life=50.0, n_clusters=2)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `cluster` | `i64` | the nearest cluster's label, read before the row is learned from | while withheld, which includes the rows before seeding: seeding waits for `warm_rows` learned rows (at least `n_clusters`; by default 500, or `n_clusters` where that is more), and under `init="first"` past them until `n_clusters` distinct rows have come, holding at most `max(warm_rows, 1000)` rows | its row |
| `dist` | `f64` | distance from the row to the center `cluster` was read from, in EW standard deviations under `standardize` and in the features' own units otherwise | where `cluster` is | its row |
| `dist_second` | `f64` | distance to the second-nearest center, so `dist_second - dist` is the margin | where `cluster` is, and throughout when `n_clusters` is 1 | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | its row |

Under `emit_distances=True, emit_inertia=True, emit_radius=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `dist_0` | `f64` | distance from the row to center `<j>`, in EW standard deviations under `standardize` and in the features' own units otherwise | where `cluster` is | its row |
| `dist_1` | `f64` | distance from the row to center `<j>`, in EW standard deviations under `standardize` and in the features' own units otherwise | where `cluster` is | its row |
| `inertia` | `f64` | exponentially weighted sum of squared distances to the nearest center accumulated before this row | where `cluster` is | its row |
| `radius` | `f64` | the radius of `cluster`'s cluster before this row: the root of its EW mean squared distance from its center, in the units of `dist` | where `cluster` is | its row |
| `cluster_weight` | `f64` | the EW weight of the rows `cluster`'s cluster was learned from, before this row and before its decay, as `weight_sum` is for the model | where `cluster` is | its row |
| `dist_scaled` | `f64` | `dist / radius`, the row's distance in its own cluster's radii; for a round Gaussian cluster its square is near an `F(p, p·m)` draw, `p` features and `m` the cluster's effective number of rows | where `cluster` is, and where `radius` is 0 (a cluster with no spread) | its row |
| `far` | `bool` | true when the row is beyond the cut that keeps a row out of its cluster: its squared distance above `1 + 4·sqrt(2/p)` times the clusters' typical squared radius | where `cluster` is, and while there is no cut: until a cluster has learned 10 rows with a spread, and throughout under `split_merge=0`, which holds no row out | its row |

## `gmm`

The fields of `rp.spec.gmm("m", features=["x0", "x1"], half_life=50.0, n_components=2)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `cluster` | `i64` | the most responsible component, from 0, read before the row is learned from | while withheld, which includes every row before the start: the start waits until its buffer identifies its components, tells them from one fewer and stops moving | its row |
| `loglik` | `f64` | the row's log-density under the mixture, `log f(x)` | while withheld, which includes every row before the start: the start waits until its buffer identifies its components, tells them from one fewer and stops moving | its row |
| `dist` | `f64` | the row's Mahalanobis distance to `cluster`'s component | while withheld, which includes every row before the start: the start waits until its buffer identifies its components, tells them from one fewer and stops moving | its row |
| `p_0` | `f64` | component `<j>`'s responsibility for the row, from 0; they sum to 1 | while withheld, which includes every row before the start: the start waits until its buffer identifies its components, tells them from one fewer and stops moving | its row |
| `p_1` | `f64` | component `<j>`'s responsibility for the row, from 0; they sum to 1 | while withheld, which includes every row before the start: the start waits until its buffer identifies its components, tells them from one fewer and stops moving | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's fields are null, as for every model; two of a `gmm` start's own: `not_converged`, a start whose fit still moves between tries of its buffer, and `above_max_state_bytes`, a buffer at its `max_state_bytes` with no start, which is never forced. Before the start, `below_warm_rows` until the start is first tried, then `not_identified` or `not_separated` for the condition that failed | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | its row |

## `micro`

The fields of `rp.spec.micro("m", features=["x0", "x1"], half_life=50.0, eps=0.3)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `cluster` | `i64` | the nearest cluster's label, read before the row is learned from | while withheld, and while no summary is established | its row |
| `dist` | `f64` | distance from the row to the center `cluster` was read from, in EW standard deviations under `standardize` and in the features' own units otherwise | where `cluster` is | its row |
| `micro_id` | `i64` | id of the summary the row joins, or the one it opens when none can take it | while withheld | its row |
| `outlier` | `bool` | true when no established summary takes the row | while withheld | its row |
| `n_clusters` | `i64` | clusters currently linked | while withheld | its row |
| `n_micro` | `i64` | live summaries | while withheld | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | its row |

## `ew_class`

The fields of `rp.spec.ew_class("m", features=["x0"], half_life=50.0, label="y", classes=["a", "b"], precision_prior=1.0)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `class` | `enum` | the most likely class label | while withheld, before any row has carried a class, and on a row whose class covariance cannot be factorized | its row |
| `p_a` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class, and on a row whose class covariance cannot be factorized | its row |
| `p_b` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class, and on a row whose class covariance cannot be factorized | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

## `hoeffding_tree_classifier`

The fields of `rp.spec.hoeffding_tree_classifier("m", features=["x0"], label="y", classes=["a", "b"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `class` | `enum` | the most likely class label | while withheld, before any row has carried a class, and on a row whose leaf holds no weight or whose naive Bayes scores cannot be normalized | its row |
| `p_a` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class, and on a row whose leaf holds no weight or whose naive Bayes scores cannot be normalized | its row |
| `p_b` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class, and on a row whose leaf holds no weight or whose naive Bayes scores cannot be normalized | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `alternate_share=0.25, emit_n_replaced=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `n_replaced` | `i64` | the trees (`arf_classifier`), subtrees replaced by their alternates (`hat_classifier`, `hoeffding_tree_classifier`) or members (the online bagging and boosting wrappers) replaced on a drift before this row | never | its row |

## `amf_classifier`

The fields of `rp.spec.amf_classifier("m", features=["x0"], label="y", classes=["a", "b"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `class` | `enum` | the most likely class label | while withheld, before any row has carried a class | its row |
| `p_a` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class | its row |
| `p_b` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `hat_classifier`

The fields of `rp.spec.hat_classifier("m", features=["x0"], label="y", classes=["a", "b"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `class` | `enum` | the most likely class label | while withheld, before any row has carried a class | its row |
| `p_a` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class | its row |
| `p_b` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `emit_n_replaced=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `n_replaced` | `i64` | the trees (`arf_classifier`), subtrees replaced by their alternates (`hat_classifier`, `hoeffding_tree_classifier`) or members (the online bagging and boosting wrappers) replaced on a drift before this row | never | its row |

## `sgt_classifier`

The fields of `rp.spec.sgt_classifier("m", features=["x0"], label="y", classes=["a", "b"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `class` | `enum` | the most likely class label | while withheld, before any row has carried a class | its row |
| `p_a` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class | its row |
| `p_b` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `arf_classifier`

The fields of `rp.spec.arf_classifier("m", features=["x0"], label="y", classes=["a", "b"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `class` | `enum` | the most likely class label | while withheld, before any row has carried a class | its row |
| `p_a` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class | its row |
| `p_b` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `emit_n_replaced=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `n_replaced` | `i64` | the trees (`arf_classifier`), subtrees replaced by their alternates (`hat_classifier`, `hoeffding_tree_classifier`) or members (the online bagging and boosting wrappers) replaced on a drift before this row | never | its row |

## `online_bagging_classifier`

The fields of `rp.spec.online_bagging_classifier("m", features=["x0"], label="y", classes=["a", "b"], base={"type": "hoeffding_tree_classifier"}, n_models=3)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `class` | `enum` | the most likely class label | while withheld, before any row has carried a class, and on a row whose class covariance cannot be factorized | its row |
| `p_a` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class, and on a row whose class covariance cannot be factorized | its row |
| `p_b` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class, and on a row whose class covariance cannot be factorized | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `emit_n_replaced=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `n_replaced` | `i64` | the trees (`arf_classifier`), subtrees replaced by their alternates (`hat_classifier`, `hoeffding_tree_classifier`) or members (the online bagging and boosting wrappers) replaced on a drift before this row | never | its row |

## `online_boosting_classifier`

The fields of `rp.spec.online_boosting_classifier("m", features=["x0"], label="y", classes=["a", "b"], base={"type": "hoeffding_tree_classifier"}, n_models=3)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `class` | `enum` | the most likely class label | while withheld, before any row has carried a class, and on a row whose class covariance cannot be factorized | its row |
| `p_a` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class, and on a row whose class covariance cannot be factorized | its row |
| `p_b` | `f64` | posterior probability of class `<label>` | while withheld, before any row has carried a class, and on a row whose class covariance cannot be factorized | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `emit_n_replaced=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `n_replaced` | `i64` | the trees (`arf_classifier`), subtrees replaced by their alternates (`hat_classifier`, `hoeffding_tree_classifier`) or members (the online bagging and boosting wrappers) replaced on a drift before this row | never | its row |

## `knn_classifier`

The fields of `rp.spec.knn_classifier("m", features=["x0"], half_life=50.0, label="y", classes=["a", "b"], window_rows=50)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `class` | `enum` | the most likely class label | while withheld, as while the window holds fewer than `n_neighbors` labeled rows (`below_warm_rows`) | its row |
| `p_a` | `f64` | posterior probability of class `<label>` | while withheld, as while the window holds fewer than `n_neighbors` labeled rows (`below_warm_rows`) | its row |
| `p_b` | `f64` | posterior probability of class `<label>` | while withheld, as while the window holds fewer than `n_neighbors` labeled rows (`below_warm_rows`) | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `multinomial`

The fields of `rp.spec.multinomial("m", features=["x0"], half_life=50.0, label="y", classes=["a", "b"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `class` | `enum` | the most likely class label | while withheld, as before the start's first batch fit, and at a row where the probabilities' expected excess log loss is above `max_se² / 8` nats (`not_identified`) | its row |
| `p_a` | `f64` | posterior probability of class `<label>` | while withheld, as before the start's first batch fit, and at a row where the probabilities' expected excess log loss is above `max_se² / 8` nats (`not_identified`) | its row |
| `p_b` | `f64` | posterior probability of class `<label>` | while withheld, as before the start's first batch fit, and at a row where the probabilities' expected excess log loss is above `max_se² / 8` nats (`not_identified`) | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), before the start's first batch fit, and while the learned rows do not place every class's share to `max_se` on the log-odds scale; a row can carry probabilities and no `coef`, or the reverse | the row's known time |

## `ordinal`

The fields of `rp.spec.ordinal("m", features=["x0"], half_life=50.0, label="y", classes=["a", "b"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `class` | `enum` | the most likely class label | while withheld, as before the start's first batch fit, and at a row where the probabilities' expected excess log loss is above `max_se² / 8` nats (`not_identified`) | its row |
| `p_a` | `f64` | probability of class `<label>` under the fitted cumulative link, `F(θ_c − η) − F(θ_{c−1} − η)` | while withheld, as before the start's first batch fit, and at a row where the probabilities' expected excess log loss is above `max_se² / 8` nats (`not_identified`) | its row |
| `p_b` | `f64` | probability of class `<label>` under the fitted cumulative link, `F(θ_c − η) − F(θ_{c−1} − η)` | while withheld, as before the start's first batch fit, and at a row where the probabilities' expected excess log loss is above `max_se² / 8` nats (`not_identified`) | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the slopes, one per feature, then the thresholds between neighboring classes, statsmodels' `OrderedModel` order | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), before the start's first batch fit, and while the learned rows do not place every class's share and threshold's level to `max_se` on the log-odds scale; a row can carry probabilities and no `coef`, or the reverse | the row's known time |

## `seqtest`

The fields of `rp.spec.seqtest("m", targets=["y"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `log_e_pos_y` | `f64` | log of the e-process betting the sign of `<t>` is positive: 0 is no evidence, and `log(20)`, about 3.0, is evidence at level 0.05 | while withheld | its row |
| `log_e_neg_y` | `f64` | log of the e-process betting it is negative | while withheld | its row |
| `n_pos_y` | `i64` | learned rows whose `<t>` was positive | while withheld | its row |
| `n_neg_y` | `i64` | learned rows whose `<t>` was negative | while withheld | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `corrchange`

The fields of `rp.spec.corrchange("m", features=["x0", "x1"], window_rows=20)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `stat` | `f64` | the test statistic, this row included, for the span, the pair of windows or the monitored row | while withheld, and on every row but those a test is due on | its row |
| `crit` | `f64` | the critical value `stat` is compared against | where `stat` is | its row |
| `flag` | `bool` | true on the row where `stat` crossed `crit` | where `stat` is; and on a `"monitor"` span past `crit` whose two columns' scale ratio moved inside it (`withheld_reason` `scale_ratio_moved`) | its row |
| `since_flag` | `i64` | learned rows since the last flag | where `stat` is | its row |
| `since_change` | `i64` | on a flag, the rows since the change it dates, through the flag's row from the first changed one | on every row but a flag's; and on a `"sequential"` flag of the test between pairs (without `scalar`) where either column of the flagged pair is constant over the monitored rows before it | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

Under `emit_n_flagged=True`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `n_flagged` | `i64` | count of pairs flagged at the adjusted level on the report | where `flag` is | its row |

## `bocpd`

The fields of `rp.spec.bocpd("m", features=["x0", "x1"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `p_change` | `f64` | `P(run length <= 1)` once this row's evidence is in: the mass sitting on a change at or just before this row, the one `bocpd` field read after the row | while withheld, which includes the learned rows held to set a prior that `mean_prior` or `covariance_prior` leaves out: by default until Kish's effective size of their weights reaches 9 (and, under `covariance_type="full"`, more rows than the feature count plus 1), for up to twice those rows where `warm_outlier_threshold` leaves values out, or the feature count plus 2 rows where they set only the mean; and on a row whose predictive cannot be evaluated (counted by `ModelBank.solve_failures()`) | its row |
| `run_mode` | `i64` | most likely run length *before* this row, so the current run began `run_mode` rows before this one | while withheld, which includes the learned rows held to set a prior that `mean_prior` or `covariance_prior` leaves out: by default until Kish's effective size of their weights reaches 9 (and, under `covariance_type="full"`, more rows than the feature count plus 1), for up to twice those rows where `warm_outlier_threshold` leaves values out, or the feature count plus 2 rows where they set only the mean; and on a row whose predictive cannot be evaluated (counted by `ModelBank.solve_failures()`) | its row |
| `run_mean` | `f64` | posterior mean run length | while withheld, which includes the learned rows held to set a prior that `mean_prior` or `covariance_prior` leaves out: by default until Kish's effective size of their weights reaches 9 (and, under `covariance_type="full"`, more rows than the feature count plus 1), for up to twice those rows where `warm_outlier_threshold` leaves values out, or the feature count plus 2 rows where they set only the mean; and on a row whose predictive cannot be evaluated (counted by `ModelBank.solve_failures()`) | its row |
| `pred_x0` | `f64` | the predictive mean for feature `<f>` under the fitted model | while withheld, which includes the learned rows held to set a prior that `mean_prior` or `covariance_prior` leaves out: by default until Kish's effective size of their weights reaches 9 (and, under `covariance_type="full"`, more rows than the feature count plus 1), for up to twice those rows where `warm_outlier_threshold` leaves values out, or the feature count plus 2 rows where they set only the mean; and on a row whose predictive cannot be evaluated (counted by `ModelBank.solve_failures()`) | its row |
| `pred_x1` | `f64` | the predictive mean for feature `<f>` under the fitted model | while withheld, which includes the learned rows held to set a prior that `mean_prior` or `covariance_prior` leaves out: by default until Kish's effective size of their weights reaches 9 (and, under `covariance_type="full"`, more rows than the feature count plus 1), for up to twice those rows where `warm_outlier_threshold` leaves values out, or the feature count plus 2 rows where they set only the mean; and on a row whose predictive cannot be evaluated (counted by `ModelBank.solve_failures()`) | its row |
| `loglik` | `f64` | log predictive density of the row, under the model as it stood before the row | while withheld, which includes the learned rows held to set a prior that `mean_prior` or `covariance_prior` leaves out: by default until Kish's effective size of their weights reaches 9 (and, under `covariance_type="full"`, more rows than the feature count plus 1), for up to twice those rows where `warm_outlier_threshold` leaves values out, or the feature count plus 2 rows where they set only the mean; and on a row whose predictive cannot be evaluated (counted by `ModelBank.solve_failures()`) | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `hmm`

The fields of `rp.spec.hmm("m", features=["x0", "x1"], half_life=50.0, n_components=2, precision_prior=0.1)`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `filtered_state0` | `f64` | posterior probability of state `<j>` before this row | while withheld, which includes the `warm_rows` learned rows (by default 1,000, or `n_components` where that is more) that seed the states | its row |
| `filtered_state1` | `f64` | posterior probability of state `<j>` before this row | while withheld, which includes the `warm_rows` learned rows (by default 1,000, or `n_components` where that is more) that seed the states | its row |
| `predicted_state0` | `f64` | one-step-ahead probability of state `<j>` | while withheld, which includes the `warm_rows` learned rows (by default 1,000, or `n_components` where that is more) that seed the states | its row |
| `predicted_state1` | `f64` | one-step-ahead probability of state `<j>` | while withheld, which includes the `warm_rows` learned rows (by default 1,000, or `n_components` where that is more) that seed the states | its row |
| `state` | `i64` | the most likely state for this row: the one with the largest `predicted_state<j>` | while withheld, which includes the `warm_rows` learned rows (by default 1,000, or `n_components` where that is more) that seed the states | its row |
| `loglik` | `f64` | log predictive density of the row, under the model as it stood before the row | while withheld, which includes the `warm_rows` learned rows (by default 1,000, or `n_components` where that is more) that seed the states | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | its row |

Under `targets=["y"], smooth_lag=5`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `pred_y` | `f64` | with `targets`, the prediction for `<t>` before this row: each regime's regression mean, weighted by `predicted_state<j>` | while withheld, which includes the `warm_rows` learned rows that fit the regimes and the rows before the target's `order` lags are in hand | its row |
| `smoothed_state0` | `f64` | fixed-lag smoothed probability of state `<j>` at `smooth_lag` learned rows earlier, conditioned on every observation up to this row; `list[f64]` under `embargo`, one element per emitting release. Under `smooth_span`, `list[f64]` on every row: one element per learned row whose span this row closes, its probability given every row learned before the clock was `smooth_span` past it, read before this row | while withheld, before `smooth_lag` learned rows have arrived after seeding, on rows of weight 0, and during `predict`; under `smooth_span`, on every row that closes no span | its row |
| `smoothed_state1` | `f64` | fixed-lag smoothed probability of state `<j>` at `smooth_lag` learned rows earlier, conditioned on every observation up to this row; `list[f64]` under `embargo`, one element per emitting release. Under `smooth_span`, `list[f64]` on every row: one element per learned row whose span this row closes, its probability given every row learned before the clock was `smooth_span` past it, read before this row | while withheld, before `smooth_lag` learned rows have arrived after seeding, on rows of weight 0, and during `predict`; under `smooth_span`, on every row that closes no span | its row |
| `smoothed_for` | `clock` | the clock of the row `smoothed_state<j>` describes, in the clock column's own type; with no clock, the row's index in its group; `list[clock]` parallel to `smoothed_state<j>` under `embargo` or `smooth_span` | where `smoothed_state<j>` is | the row's known time |

## `hawkes`

The fields of `rp.spec.hawkes("m", targets=["y"], half_life=50.0, kernel_decays=[1.0, 5.0])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `intensity_y` | `f64` | node `<t>`'s intensity, its expected events per unit of the clock, just before this row's events, from the fit on the rows before | while withheld, and while the events do not identify the fit (`not_identified`): before every node has had an event, under a window while it holds no event of a node before the row, and while two of its terms cannot be told apart | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

## `bandit`

The fields of `rp.spec.bandit("m", features=["x0"], half_life=50.0, arm="arm", arms=["a", "b"], reward="y")`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `arm` | `enum` | the recommended arm, read before this row is learned | while withheld | its row |
| `score` | `f64` | the score of the recommended arm under the active policy | while withheld | its row |
| `score_a` | `f64` | arm `<arm>`'s score under the active policy (UCB, Thompson sample, or greedy mean reward) | while withheld | its row |
| `score_b` | `f64` | arm `<arm>`'s score under the active policy (UCB, Thompson sample, or greedy mean reward) | while withheld | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
| `coef` | `list[f64]` | the numbers behind the fit as one list ([shared field](#fields-most-models-write)) | on every row but those `coef_every` or `max_rows_between_coefs` fills (by default, each group's last row not skipped in each chunk), and before the model has anything to report | the row's known time |

Under `policy="epsilon_greedy"`, it also writes:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `p_arm` | `f64` | the probability this row's own draw gave the recommended arm under `policy="epsilon_greedy"`: `1 - epsilon + epsilon / K` for the greedy arm, `epsilon / K` for a non-greedy arm; every row of positive weight draws afresh, and a zero-weight row shares the next row's draw | while withheld | its row |

## `half_space_trees`

The fields of `rp.spec.half_space_trees("m", features=["x0"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `score` | `f64` | normalized anomaly score in `[0, 1]` from the previous tumbling reference window: values near 1 denote sparse (anomalous) regions, values near 0 dense regions | while withheld, including the first tumbling window of `window_rows` learned rows (`below_warm_rows`) | its row |
| `weight_sum` | `f64` | the weight of the reference window the row is scored against, which `min_weight` reads (in the first window, the weight learned so far), before the model learns this row ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |

## `random_cut_forest`

The fields of `rp.spec.random_cut_forest("m", features=["x0"])`:

| field | dtype | what it holds | also null | known at |
|---|---|---|---|---|
| `score` | `f64` | mean collusive displacement (CoDisp) across the forest, non-negative and at most `tree_size` (larger values denote stronger anomalies; 0 before any point is inserted) | while withheld, including the rows before `shingle_size` consecutive rows fill the shingle buffer (`below_warm_rows`) | its row |
| `weight_sum` | `f64` | accumulated weight before the model learns this row, and before its own decay ([shared field](#fields-most-models-write)) | never | its row |
| `settled_frac` | `f64` | how far the model had come toward its steady state under decay before this row ([shared field](#fields-most-models-write)) | where nothing decays | its row |
| `withheld_reason` | `cat` | why the row's predictions are null ([shared field](#fields-most-models-write)) | where nothing was withheld | its row |
