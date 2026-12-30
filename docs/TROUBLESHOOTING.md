<!-- kind: reference -->
# Troubleshooting

Diagnose rheon errors, warnings, memory spikes, null predictions, and silent statistical traps by verbatim message or symptom. Every diagnostic command runs directly on `ModelBank` or a Polars output frame, and every entry links to the reference or how-to that explains the fix in depth.

## Quick symptom index

Match your error message or runtime symptom to the section and first action that resolves it.

| symptom or error message | section | first action |
|---|---|---|
| `"gap_cap is required when clock is given"` or `"needs a half_life"` | [Spec and schema refusals](#spec-and-schema-refusals) | add finite positive `gap_cap` (or `half_life` / `float("inf")`) |
| `"is Datetime(...), a temporal clock, but half_life is a plain number"` | [Spec and schema refusals](#spec-and-schema-refusals) | use duration strings (`"10m"`) for temporal clocks, numbers for numeric clocks |
| `WrongTypeError` (`"must be a number, but it is String"`) or `ColumnNotFoundError` | [Spec and schema refusals](#spec-and-schema-refusals) | cast or encode string features in `with_columns`; verify column names |
| `"fit_predict needs an embargo of at least ..."` | [Spec and schema refusals](#spec-and-schema-refusals) | set `embargo >= window_size` or learn via `ModelBank.fit` |
| `"clock column ... steps back by ... at row ..."` or `OrderNotGuaranteedWarning` | [Clock ordering, step-backs, and `bank.is_broken`](#clock-ordering-step-backs-and-bankis_broken) | sort with `maintain_order=True`, call `bank.skip_learned`, or set `session` / `on_step_back` |
| `"the bank stopped after learning part of the chunk"` / `bank.is_broken` is `True` | [Clock ordering, step-backs, and `bank.is_broken`](#clock-ordering-step-backs-and-bankis_broken) | reload the last saved state under larger caps and replay the chunk |
| `"above max_state_bytes"`, `"above max_total_bytes"`, `"above window_budget"`, `"above max_held_rows"` | [Memory caps, budgets, and unexpected RSS growth](#memory-caps-budgets-and-unexpected-rss-growth) | inspect `bank.total_bytes()`, close finished keys with `group_close`, or increase the cap |
| high process RSS while `bank.total_bytes()` stays small | [Memory caps, budgets, and unexpected RSS growth](#memory-caps-budgets-and-unexpected-rss-growth) | remove upstream `.collect()`/`.sort()`, move `filter` after the bank, set `POLARS_ROW_GROUP_PREFETCH_SIZE=1` |
| predictions are all null (`withheld_reason` non-null) or `ReadinessWarning` | [All-null predictions and `withheld_reason` codes](#all-null-predictions-and-withheld_reason-codes) | count `withheld_reason`, inspect `bank.summary()`, and enable `emit_target_weight=True` |
| narrow SEs, singular fits, stalled `garch`/`gmm`/`sarima`, corrupt state, or AVX2 crash | [Statistical, numerical, and operational traps](#statistical-numerical-and-operational-traps) | run `bank.check()`, enable `emit_robust_se=True`, or install `rheon-compat` |

## Spec and schema refusals

Every spec and input schema is checked before any row is learned, leaving bank state untouched on refusal ([What the bank refuses](MODELS.md#what-the-bank-refuses)). Catch refusals cleanly by exception class: `rheon.ColumnNotFoundError` subclasses both Polars' `ColumnNotFoundError` and `ValueError`, `rheon.WrongTypeError` subclasses `TypeError`, and `rheon.RefusedValueError` subclasses `ValueError`.

| verbatim error fragment | cause | fix | reference |
|---|---|---|---|
| `"gap_cap is required when clock is given, but it is not set"` | a spec sets `clock=` without `gap_cap=` | pass a finite positive `gap_cap` in the clock's units | [The clock's policy](MODELS.md#the-clocks-policy) |
| `"this model needs a half_life, and none is given"` | decaying spec omitted `half_life` and `lam` | pass `half_life=` in clock units, or `float("inf")` for no decay | [The clock and its units](MODELS.md#the-clock-and-its-units) |
| `"is Datetime(...), a temporal clock, but half_life is a plain number"` | plain numeric clock parameter passed for a `Datetime`, `Date`, or `Duration` clock | pass durations (`"10m"`, `pl.duration(minutes=10)`) or cast the clock to numeric units | [Two clocks, one rate](MODELS.md#two-clocks-one-rate) |
| `"is a duration, but clock column ... is Float64, which has no unit to measure it in"` | duration string or `timedelta` passed for a numeric clock | pass plain numbers matching the column's units, or convert the column to `Datetime` / `Duration` | [The clock and its units](MODELS.md#the-clock-and-its-units) |
| `"is both a target and a feature"` | same column appears in both `targets=` and `features=` | remove it from `features`, or lag it via `pl.col("y").shift(1)` before the bank | [What a spec names](MODELS.md#what-a-spec-names) |
| `"lists ... more than once"` / `"two specs are named ..."` / `"has the same name as an input column"` | duplicate column in a list, duplicate spec name, or spec colliding with an input column | deduplicate column lists or rename the spec | [Refused specs](MODELS.md#refused-specs) |
| `"feature column ... must be a number, but it is String"` (`WrongTypeError`) | non-numeric column passed as a feature, target, weight, or clock | cast numeric text with `.cast(pl.Float64)` or encode categories as Boolean indicators in `with_columns` | [Refused specs](MODELS.md#refused-specs) |
| `"is not in the input, whose columns are ..."` (`ColumnNotFoundError`) or `"has no column"` (`rheon.gram`) | referenced column is missing from the frame or Gram | check column spelling or add the column before the bank | [What the bank refuses](MODELS.md#what-the-bank-refuses) |
| `"fit_predict needs an embargo of at least ..."` | forward `reverse=True` formula target ran under `fit_predict` with missing or short `embargo` | set `embargo >= window_size`, or learn without predictions via `ModelBank.fit` / `rheon --no-output` | [Make a target that looks ahead](how-to/make-a-target-that-looks-ahead.md) |
| `"loss=\"poisson\" takes a count, which is never negative"` / `"family=\"gamma\" takes a positive amount, above 0"` | target value outside the domain of `sgd`, `glm`, or `kalman(family=...)` | set out-of-domain targets to `null` (predicted without learning) or pick a matching loss/family | [`glm`](models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) |
| `"a weight must be at least 0"` | negative entry in the `weight=` column | use `0` to predict without learning, or `null` to skip the row | [Weight rows](how-to/weight-rows.md) |
| `"was renamed ..."` (`TypeError` / `AttributeError`) or `RheonDeprecationWarning` | pre-2.0 or renamed keyword/function such as `halflife`, `k`, or root `rp.ewm_mean` | use the canonical replacement named in the error (`half_life`, `n_clusters`, `rp.ops.ewm_mean`) | [Names that changed](VERSIONS.md#names-that-changed) |

Check input column names and types lazily before launching a long run by inspecting `collect_schema()` and validating specs on a zero-row slice:

```python
import polars as pl
from rheon import polars as rp

lf = pl.scan_parquet("ticks.parquet")
print(lf.collect_schema())
try:
    rp.ModelBank([spec]).fit_predict(lf.head(0).collect())
except (TypeError, ValueError) as err:
    print(f"{type(err).__name__}: {err}")
```

## Clock ordering, step-backs, and `bank.is_broken`

A model bank processes each group's rows strictly in arrival order and validates every clock column before learning a chunk. See [Put rows in clock order](how-to/put-rows-in-clock-order.md) and [Handle sessions, gaps and steps back](how-to/handle-sessions-gaps-and-steps-back.md).

| verbatim error or warning | cause | fix |
|---|---|---|
| `"clock column ... steps back by ... at row ... so the bank refused the chunk and learned none of it"` | unsorted rows, overlapping resume input, new session without `session=`, or a late event | sort by clock with `maintain_order=True`; drop learned rows with `bank.skip_learned` (`--skip-learned`); add `session=` + `session_gap=`; or set `restart_after_step_back` / `on_step_back="skip"` |
| `"has a null, NaN or infinite value at row ..."` | missing or non-finite value in the `clock=` column | drop or fill null/non-finite clock rows before the bank ([DATA-QUALITY.md](DATA-QUALITY.md#the-range-of-numbers)) |
| `"steps from ... to ... a difference too large for a float"` | extreme float clock values (magnitude past `1e100` or overflowing float64 difference) | shift or rescale the float clock column, or store timestamps as `Datetime` / `Int64` |
| `OrderNotGuaranteedWarning` | upstream Polars `join`, `group_by`, `unique`, or `sort` can shuffle rows across runs | pass `maintain_order="left"` on `join`, `maintain_order=True` on `group_by`/`sort`, or sort after `unique` |
| `"the bank stopped after learning part of the chunk"` | a mid-chunk state cap or window budget refusal latched `bank.is_broken` to `True` | inspect `bank.is_broken`, reload the last saved state under larger caps, and replay the refused chunk |

**Distinguish pre-pass refusals from mid-chunk stops by reading `bank.is_broken`.** Most refusals (step-backs, schema mismatches, negative weights, pre-pass byte checks) fail before learning a single row, leaving `bank.is_broken == False` so a Python loop can fix the chunk and retry on the same bank. Once a refusal occurs mid-chunk, `bank.is_broken` flips to `True` and every subsequent call on that bank raises `ValueError` naming the original error. Recover by loading the last saved state under higher caps and feeding the chunk again.

Verify clock monotonicity within every `(group, session)` pair and check `bank.is_broken` directly:

```python
# Count backward clock steps per group and session before feeding the bank.
steps_back = (
    pl.scan_parquet("ticks.parquet")
    .select((pl.col("t").diff().over("stock_id", "session") < 0).sum())
    .collect()
    .item()
)
print("steps back:", steps_back, "| bank broken:", bank.is_broken)
```

## Memory caps, budgets, and unexpected RSS growth

rheon bounds logical state at per-group and whole-bank levels, while process RSS includes Polars read-ahead buffers and query steps ahead of the bank. See [Bound a run's memory](how-to/bound-memory.md) and [What a group holds](MODELS.md#what-a-group-holds).

| symptom or verbatim message | cause | fix |
|---|---|---|
| `"above max_state_bytes"` / `"above the default max_state_bytes of 262144"` | one group's clock window, embargo buffer, grid instances, or startup buffer exceeded its byte share | increase `max_state_bytes` (at most `max_total_bytes`, which can be increased too), shorten the clock window or embargo, or pass `max_held_rows` so embargo rows reserve their own slice instead of halving the model's share |
| `"above max_total_bytes"` | total logical bytes across all active specs and groups crossed `max_total_bytes` (often due to unbounded group keys like dates or order IDs) | enable `group_close="monotone"` or `"session"`, call `bank.drop_groups(...)`, or increase `max_total_bytes` (`float("inf")` disables the cap) |
| `"above window_budget"` / `"above the default window_budget of 256 MiB"` | stored hard-window snapshots exceeded `window_budget` | increase `window_budget={"refuse": MiB}`, switch to `window_budget={"thin": MiB}`, or widen `snapshot_every` and `max_rows_between_snapshots` ([Forget rows past a window](how-to/forget-rows-past-a-window.md)) |
| `"above max_held_rows"` | rows awaiting an `embargo` or `label_clock` exceeded `max_held_rows` | shorten `embargo`, increase `max_held_rows` alongside `max_state_bytes`, or use `held_overflow="drop_oldest"` (supported under `label_clock`, never `embargo`) |
| `"would hold more than refit_budget"` (`ReadinessWarning`) | many active short groups exhausted the `320 MiB` default `refit_budget` on `huber`, `quantile`, `sgd(loss="huber")`, `glm`, `expectile`, or `marginal` | inspect `bank.summary()["refit_given_up"]`, increase `refit_budget`, close completed groups earlier, or set `huber_refit_rows=0` / `quantile_refit_rows=0` |
| process RSS grows even though `bank.total_bytes()` is small | upstream Polars `.collect()`, `.sort()`, grouped `.rolling_*()`, `filter`/`with_columns` ahead of the bank, wide `chunk_size`, heavy Polars read-ahead, or py-polars `< 1.37.0` | stream from `pl.scan_parquet` to `sink_parquet`, move `filter`/`with_columns` after `.rheon.fit_predict`, set `POLARS_ROW_GROUP_PREFETCH_SIZE=1`, set `POLARS_MAX_THREADS=4` before importing Polars, and upgrade to `polars>=1.37.0` ([The floor and the ceiling](VERSIONS.md#the-floor-and-the-ceiling)) |

**Caps are runtime settings rather than model parameters.** If a saved state exceeds your caller's caps, reload it with larger `max_state_bytes` or `max_total_bytes` without refitting from scratch.

Inspect live logical bytes, serialized size, active groups, and skipped refits directly on the bank:

```python
print("logical bytes:", bank.total_bytes(), "| state file bytes:", len(bank.save_bytes()))
print("active groups:", bank.groups().height)
summary = bank.summary()
if "refit_given_up" in summary.columns:
    print("refits given up:", summary["refit_given_up"].sum())
```

## All-null predictions and `withheld_reason` codes

Predictions are null for two distinct reasons. First, a row with a null, NaN, or infinite feature or weight is a **skipped row**: every output field (including `withheld_reason`) is null and `bank.summary()["rows_skipped"]` increments. Second, a non-skipped row can be **withheld** by a readiness gate or model-specific condition: `pred_<target>` and fit-derived fields are null while `weight_sum`, `settled_frac`, and `withheld_reason` stay populated. See [Warm-up gates](MODELS.md#warm-up-gates) and [OUTPUTS.md](OUTPUTS.md#fields-most-models-write).

**Watch for sparse targets when `weight_sum` already clears `min_weight`.** Rows with a null target add to shared `weight_sum` without adding to that target's own learned weight. Enable `emit_target_weight=True` to inspect `weight_sum_<target>` beside `weight_sum` ([Fit targets that go missing on different rows](how-to/fit-targets-that-go-missing-on-different-rows.md)).

**Watch for `ReadinessWarning` once `settled_frac >= 0.95`.** The bank emits a one-time `ReadinessWarning` if a coefficient stays ridge-dominated (`support_coef < 0.5`) or if `min_weight` / `max_error_inflation` will still withhold every row one half-life ahead at the observed arrival rate.

Every `withheld_reason` value appears in this table in exact gate precedence order, followed by the two per-target `dist_fit` codes:

| `withheld_reason` code | models | what it means | first action |
|---|---|---|---|
| `below_min_settled_frac` | all decaying models | `settled_frac < min_settled_frac` | wait for more elapsed clock time or lower `min_settled_frac` |
| `below_min_weight` | all models with `min_weight` | `weight_sum` (or per-target `weight_sum_<t>`) is below `min_weight` | wait for more weight, enable `emit_target_weight=True`, or lower `min_weight` |
| `above_max_error_inflation` | `ewridge`, `rls`, `lasso`, `kalman`, `glm`, `ar`, `vector_ar`, `hawkes`, `tobit` | estimation error inflates prediction error past `max_error_inflation` | increase `half_life`, reduce feature count, add `ridge`, or increase `max_error_inflation`; on `rls` and `kalman` more rows alone clear it at any `half_life`, unless the weights grow by several percent a row without end ([the noise gate](explanation/warm-up-and-readiness.md#the-noise-gate-estimation-error-against-the-noise)) |
| `below_warm_rows` | `kmeans`, `hmm`, `bocpd`, `garch`, `dcc`, `dist_fit`, `holt`, `kalman`, `deco`, `sarima`, `tobit`, `half_space_trees` (learned bounds), `hoeffding_tree_classifier`, `hoeffding_tree_regressor`, `amf_classifier`, `amf_regressor`, `dynamic_factor`, `knn_regressor`, `knn_classifier` (fewer learned rows in the window than `n_neighbors`) | model is still collecting initial seeding, learned-bounds, or startup rows | wait until `warm_rows` / `warm_span` or the first window completes, or lower `warm_rows` (for the neighbor models, `n_neighbors`) |
| `ill_conditioned` | `ewridge`, `huber`, `quantile`, `expectile`, `krls`, `gmm` | the kernel matrix or a covariance matrix is near-singular; on the regressions, distinct features are too nearly dependent for the running sums to tell apart, and the target depends on what is lost (an exact duplicate or sum is served; one-pass `expectile` withholds near dependence whatever the target) | on the regressions, pass the features' difference as a feature, drop one, or add a positive `ridge`; for squared loss (`ewridge`), `rls` is another way. On `krls` and `gmm`, add a positive `ridge`. Inspect `bank.check()` |
| `unstable_rate` | `sgd` (legacy saved states) | step size exceeded stability bound in an older saved state | lower `learning_rate` or refit with current per-step capping |
| `not_identified` | `garch`, `hawkes`, `kalman`, `glm`, `tobit`, `multinomial`, `ordinal`, `isotonic`, `krls`, `sarima`, `ar`, `vector_ar`, `rcov` (spot), `hoeffding_tree_classifier`, `hoeffding_tree_regressor`, `amf_classifier`, `amf_regressor`, `hat_classifier`, `hat_regressor`, `sgt_classifier`, `sgt_regressor`, `amrules`, `arf_classifier`, `arf_regressor`, `dynamic_factor`, `knn_regressor` (RBF), `quantile` | observed rows do not yet identify parameters (for `quantile`, about two rows a coefficient by Kish's size of the decayed weights; for `multinomial`/`ordinal`, uncertain probabilities past `max_se`), query lies outside observed `isotonic` support, hard window emptied, or the RBF system through the neighbors is singular | gather more rows, shorten `gap_cap` below `window_size`, lengthen `quantile`'s `half_life` past 0.71 rows a coefficient, give the RBF a positive `smoothing`, or adjust `max_se` / link settings |
| `scale_ratio_moved` | `corrchange` | two columns' scale ratio drifted inside the span, so the correlation flag is withheld | check for variance shifts or standardize inputs first |
| `not_separated` | `pca`, `gmm` | the gap between a component's variance and a neighbor's is not past its sampling error, so its loadings and score are null (`pca`) or component failed `delta_bic` (`gmm`) | gather more rows or reduce component count `n_components` |
| `level_beyond_sample` | `tdigest`, `ddsketch` | requested quantile level lies beyond `1 / (n + 1)` or `n / (n + 1)` | wait for more rows or query less extreme quantile levels |
| `feature_negative` | `garch` (GARCH / GJR), `ew_class` (multinomial, complement) | exogenous feature was negative where variance equation requires non-negative input, or a count was negative | make volatility features non-negative or switch to `vol="egarch"`; give counts or frequencies at 0 or above, or use `likelihood="gaussian"` for real-valued features |
| `feature_not_a_category` | `ew_class` (categorical) | a feature was not a whole number from 0 to its `n_categories` less 1 | encode each feature's categories as whole numbers from 0 to its `n_categories` less 1, or give that feature a larger `n_categories` |
| `target_not_positive` | `holt` (multiplicative season) | target or updated level/seasonal factor was `<= 0` (prediction still emitted; row not learned) | shift series strictly positive or switch to additive season |
| `series_fitted_exactly` | `dynamic_factor` | the factors fit one series exactly, so its variance has too few residual degrees of freedom to weigh it by: a total beside its parts, a copy of another series, a line of others, or more factors than the panel has | leave the total or the copy out of `targets` (sum the parts' predictions for the total), or give fewer `factors`; on the first rows of any panel, wait for more rows |
| `not_converged` | `gmm`, `garch`, `dcc`, `sarima`, `dist_fit` (`withheld_reason_<t>`), `dynamic_factor`, `tobit` | startup optimizer did not reach its optimum yet, so model keeps buffering | feed more rows, verify input scaling, or pick a simpler family/order |
| `above_max_state_bytes` | `gmm`, `sarima` | startup buffer hit its `max_state_bytes` share before fitting succeeded | increase `max_state_bytes` (at most `max_total_bytes`) or lower startup window |
| `outside_link_range` | `glm`, `tobit` | linear index left valid domain (`<= 0` on `"inverse"`, `"power"`, `"identity"`, or `"sqrt"` link; outside `(0, 1)` on binomial `"identity"`), or `tobit` lower limit met or exceeded upper limit | rescale target by a power of ten, add regularization/clipping, or verify ordered `tobit` limits |
| `on_bound` | `sarima`, `dynamic_factor` | startup estimate hit a stationarity or invertibility boundary (`sarima`), or a factor VAR is not stable (`dynamic_factor`) | increase differencing order `d` / `D`, add a constant feature, or give fewer `factor_order` lags |
| `level_collapsed` | `ddsketch` | queried quantile fell inside a collapsed tail or center bucket at the cap | increase `max_state_bytes` or `relative_accuracy` |
| `inherited_label_window` | every windowed model under `label_clock` | the bank was loaded from a file an earlier version saved, and its window still holds rows that version kept by their label time (`summary()`'s `label_window_inherited`) | wait: once those rows have left the window, outputs resume as a fresh run's; or refit the bank on its input |
| `shape_unidentified` / `level_not_converged` | `dist_fit` (`withheld_reason_<t>`) | tail-shape parameter is not yet identified or quantile inversion did not converge | gather more rows or use a lighter-parameter family such as `"normal"` or `"t"` |

Count withheld reasons on any output column and inspect per-group readiness in `bank.summary()`:

```python
reasons = (
    pl.scan_parquet("out.parquet")
    .select(pl.col("ridge").struct.field("withheld_reason"))
    .collect()
    .to_series()
    .value_counts(sort=True)
)
print(reasons)
print(bank.summary().select("spec", "group", "rows_fed", "rows_skipped", "weight_sum", "weight_sum_settled"))
```

## Statistical, numerical, and operational traps

Even when a query runs cleanly with zero errors, six recurring statistical and operational issues can distort estimates or break deployments.

### Standard errors too small and inflated t-statistics

Plain `se_coef` assumes independent, homoskedastic residuals. Overlapping forward targets share shocks across consecutive rows and inflate plain t-statistics by roughly `sqrt(horizon)`, while shared daily shocks inflate t-statistics across rows inside a session. Enable `emit_robust_se=True` with `horizon_rows=` or `embargo=` for Newey-West `se_coef_hac`, or pass `robust_se_types=["hc2", "cluster"]` with `session=` for session-clustered standard errors. See [Check a coefficient's standard error](how-to/check-standard-errors.md) and [Can its t be trusted?](DIAGNOSTICS.md#can-its-t-be-trusted).

### Collinearity, unstable slopes, and low `support_coef`

Near-duplicate features produce `support_coef` near or below `0.5` and volatile coefficients. At `ridge=0`, `ewridge` still predicts: features that repeat or add up to one another get the coefficients of the smallest size that fit, in units of each feature's standard deviation, and `bank.solve_failures()` counts each such solve. Run `bank.check()` to flag constant, duplicated, or collinear columns, enable `standardize=True` with a positive `ridge`, or switch to [`rls`](models/regression.md#rls--recursive-least-squares) for square-root numerical stability. Inspect VIFs and Belsley condition numbers offline via `rp.gram.vif` and `rp.gram.condition`. See [Duplicated and collinear features](DATA-QUALITY.md#duplicated-and-collinear-features) and [Is the fit determined?](GRAM.md#is-the-fit-determined).

```python
# Check live bank diagnostics and compute Gram VIF and condition index.
print(bank.check())
g = bank.gram("ridge")[0]
print("VIF:", rp.gram.vif(g))
print("kappa:", rp.gram.condition(g)["kappa"])
```

### Non-convergence or stalled startup on likelihood models

[`garch`](models/volatility-and-distributions.md#garch--how-large-will-the-next-return-be), [`dcc`](models/volatility-and-distributions.md#dcc--how-do-the-correlations-move-from-row-to-row), [`dist_fit`](models/volatility-and-distributions.md#dist_fit--what-values-will-the-target-take), [`gmm`](models/clustering.md#gmm--a-gaussian-mixture-by-online-em), and [`sarima`](models/forecasting-and-trees.md#sarima--seasonal-arima-estimated-online) buffer startup rows until their initial likelihood fit is identified and separated. If predictions never start, inspect `withheld_reason` (`not_identified`, `not_converged`, `not_separated`, `on_bound`, `above_max_state_bytes`, `shape_unidentified`), check whether returns actually exhibit volatility clustering or stationarity, rescale extreme magnitudes, and increase `max_state_bytes` if the startup buffer capped out.

### Outlier capture and regime lag

Heavy target outliers distort squared-error models and can capture naive residual scales. Switch from [`ewridge`](models/regression.md#ewridge--exponentially-weighted-ridge-regression) to [`huber`](models/regression.md#huber--robust-regression) with default `huber_scale="mad"` and `huber_refit_rows` ([The robust scale and the refit](explanation/robust-scale.md)). When slopes drift steadily, compare [`kalman`](models/regression.md#kalman--random-walk-β-dynamic-linear-model) against a shorter `half_life` on `ewridge`. On [`kmeans`](models/clustering.md#kmeans--exponentially-weighted-k-means), watch `dead_frac` so split-merge keeps centers on active data ([Keep k-means centers on the data](how-to/keep-kmeans-centers-on-the-data.md)). On [`hmm`](models/regimes.md#hmm--which-regime-are-we-in), use a sticky transition prior when states chatter ([Keep HMM states on their regimes](how-to/keep-hmm-states-on-their-regimes.md)).

### Damaged, mismatched, or pre-1.0 state files

Every state file begins with a verified envelope (`"rheon-state"`) and ends with a 64-bit xxh3 checksum ([Saved states: what each step guarantees](STATE-WORKFLOW.md)). Loading a truncated or altered file raises `ValueError` with `"state file: it is damaged"` or `"these bytes are not a rheon bank state file"`. Passing different specs to `ModelBank.load(..., specs=...)` raises `ValueError` with `"its specs do not match the bank's specs"`, naming the exact differing parameter. Memory caps (`max_state_bytes`, `max_total_bytes`) are runtime settings and can be increased on load, whereas spec parameters must match. Pre-1.0 state files are refused with `"fit it on its input"` and must be refitted ([State files across releases](VERSIONS.md#state-files-across-releases)).

### Illegal instruction crash or CPU `RuntimeWarning` on x86-64

Default x86-64 wheels of `rheon` require AVX2, FMA, and Polars' default CPU feature set. Importing `rheon` on an older x86-64 CPU emits a `RuntimeWarning` before native code runs, and ignoring it triggers an illegal instruction crash on the first model call. Uninstall `rheon` completely before installing `rheon-compat` — installing both side by side overwrites shared files inside `rheon/` ([What the x86-64 wheels need](VERSIONS.md#what-the-x86-64-wheels-need)):

```sh
pip uninstall -y rheon
pip install "rheon-compat[polars]"
```
