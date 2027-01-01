<!-- kind: how-to -->
# Inspect a bank

Read what a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) holds, what data it saw, how much state memory it uses, and whether a refused chunk broke it. Every inspection call works live between chunks or offline from a saved state file.

A model bank maintains one independent model for each [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) and [group](../GLOSSARY.md#the-model-bank-and-what-it-reads). Inspection calls read the bank's own state directly without re-scanning input rows, reporting each group as of the last row it learned.

## Prerequisites

You need rheon with Polars and a bank that has learned from rows:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The examples read `lf`, a [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) over `ticks.parquet` with 400 rows cycling across four stocks (`b0` to `b3` in `stock_id`). Target `y` is `1 + 2·x0 − x1` plus noise.
- A live bank, or one loaded from disk with `rp.ModelBank.load` ([Save a state](save-a-state.md)).

## Read what a bank holds

A bank's properties and `groups()` report its specs, active groups, row counts, output fields, and solve health without reshaping any table.

1. **Print `repr(bank)`** to see its spec names, active group count, and total rows fed.
2. **Read `bank.rows_fed` and `bank.solve_failures()`.** `solve_failures()` counts, per group, solves that met a singular system or fell back to the previous fit.
3. **Read `bank.output_fields[name]`** to list the fields in a spec's output column.
4. **List active groups with `bank.groups()`.** It returns one row per `(spec, group)` with each group's row count and last clock value, and whether the group is `ready` and how old its last row is (`age`) at the clock you read it at (see "Read readiness at a clock" below).

This example fits one ridge per stock over `lf`, saves the bank to disk, and inspects it after reloading from the state file alone (using `lf` from [Example data](../EXAMPLE-DATA.md)):

```python
# Fit one ridge per stock lazily and save model state to disk.
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1", "x2"], clock="t", gap_cap=300.0,
                       half_life=600.0, group="stock_id")
fitted = rp.ModelBank([spec])
fitted.fit(lf)                           # learn every row without building an output frame
fitted.save("bank.state")

# Reload from the state file alone and inspect metadata, solve health, fields, and groups.
bank = rp.ModelBank.load("bank.state")   # specs are embedded in the state file
print(repr(bank))                        # 1. spec names, group count, and total rows fed
print(bank.rows_fed, bank.solve_failures()["solve_failures"].to_list())   # 2. total rows fed and per-group solve failures
print(bank.output_fields["ridge"])       # 3. output column field names for "ridge"
for spec_name, group, rows, last in bank.groups().select("spec", "group", "rows_fed", "clock_last").iter_rows():   # 4. active groups with row counts and last clock
    print(spec_name, group, rows, last)
```

```text
ModelBank(['ridge'], groups=4, rows_fed=400)
400 [0, 0, 0, 0]
['pred_y', 'resid_y', 'weight_sum', 'settled_frac', 'withheld_reason', 'coef', 'support_coef']
ridge b0 100 396.0
ridge b1 100 397.0
ridge b2 100 398.0
ridge b3 100 399.0
```

No solve met a singular system here. To recover the exact spec dictionaries the bank was built with, read `bank.specs`.

**`bank.specs` returns a read-only copy.** Because the bank runs from the state it was built from, mutating a live spec list could drift from internal state and mislabel `coef()`. Build and fit a new bank whenever you change a spec.

## Read how each fit is doing and what it was fed

Four universal methods return Polars frames summarizing learned parameters, input counts, column moments, and the latest output row:

| method | one row per | what it holds |
|---|---|---|
| `bank.coef()` | coefficient | spec, group, instance, ..., term, coef ([Read the coefficients](read-the-coefficients.md)) |
| `bank.summary(name)` | group | input counts, clock events, and warm-up readings |
| `bank.describe(name)` | input column per group | role, usable count, unusable count, and undecayed moments |
| `bank.last_row(name)` | group | the exact record `fit_predict` wrote on its last row, with `ready` and `age` read at `at=` |

Specialized readers inspect model-specific tables, closed groups, data checks, and portable JSON exports:

| method | what it returns |
|---|---|
| `bank.gram(name)` | least-squares Gram dictionaries for `ewridge`, `lasso`, and `ew_cov` |
| `bank.marginal(name)` | univariate slopes, lags, and binned mean curves for `marginal` |
| `bank.dependence(name)` | mutual information and rank dependence tables for `dependence` |
| `bank.smoothed_tail(name)` | final fixed-lag smoothed coefficients for `kalman(smooth_lag=...)` |
| `bank.audit(name)` | column, pair, and clock audit tables for `audit` |
| `bank.vector_ar(name)` | impulse dynamics, variance decompositions, and Granger tests for `vector_ar` |
| `bank.closed_groups()` | completed group summaries for specs with `group_close` ([Close groups](close-groups.md)) |
| `bank.check()` | automated input-data diagnostics ([Check data quality](check-data-quality.md)) |
| `bank.write_json()` | JSON state export ([Read a state without this library](read-a-state-without-this-library.md)) |

1. **Call each inspection method you need** on the live or reloaded bank.
2. **Reshape the returned frame with Polars** — for example, call `pivot` on `bank.coef()` to put every group's coefficients side by side.

Here each stock's estimated coefficients recover the planted truth (intercept 1, `x0` 2, `x1` −1, `x2` 0), using `lf` from [Example data](../EXAMPLE-DATA.md):

```python
# Fit one ridge per stock across lf.
spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1", "x2"], clock="t", gap_cap=300.0,
                       half_life=600.0, group="stock_id")
bank = rp.ModelBank([spec])
bank.fit(lf)

# 1. Read the four universal inspection tables.
betas = bank.coef()                    # one row per coefficient: spec, group, instance, ..., term, coef
fed = bank.summary("ridge")            # one row per group: input counts and warm-up status
cols = bank.describe("ridge")          # one row per input column per group: role, count, nulls, moments
last = bank.last_row("ridge")          # one row per group: latest output record from fit_predict

# 2. Pivot coefficients by stock and print group counts alongside b0's column moments.
wide = betas.pivot("term", index="group", values="coef")   # one row per stock, one column per term
for row in wide.iter_rows(named=True):
    print(row["group"], " ".join(f"{t} {row[t]:.2f}" for t in ["intercept", "x0", "x1", "x2"]))
for g, n_fed, n_learned, w in fed.select("group", "rows_fed", "rows_learned", "weight_sum").iter_rows():
    print(f"{g}: fed {n_fed}, learned {n_learned}, weight_sum {w:.1f}")
for c, role, n, mean, std in cols.filter(group="b0").select("column", "role", "count", "mean", "std").iter_rows():
    print(f"b0 {c} ({role}): {n} values, mean {mean:.2f}, std {std:.2f}")
```

```text
b0 intercept 1.00 x0 2.02 x1 -1.02 x2 -0.01
b1 intercept 1.01 x0 2.02 x1 -1.06 x2 0.05
b2 intercept 0.93 x0 1.94 x1 -0.99 x2 -0.04
b3 intercept 1.04 x0 1.99 x1 -0.97 x2 -0.13
b0: fed 100, learned 100, weight_sum 100.0
b1: fed 100, learned 100, weight_sum 100.0
b2: fed 100, learned 100, weight_sum 100.0
b3: fed 100, learned 100, weight_sum 100.0
b0 x0 (feature): 100 values, mean -0.04, std 0.95
b0 x1 (feature): 100 values, mean 0.03, std 1.01
b0 x2 (feature): 100 values, mean -0.09, std 0.99
b0 y (target): 100 values, mean 0.88, std 2.12
```

**`last_row()` matches `fit_predict` field for field.** It contains `pred_<target>`, `sigma_<target>`, requested metrics and intervals ([DIAGNOSTICS.md](../DIAGNOSTICS.md)), `weight_sum`, and `coef` when emitted on that row. Before a group receives a non-[skipped](../GLOSSARY.md#the-model-bank-and-what-it-reads) row, its record is all nulls.

**Read readiness at a clock with `at=`.** `bank.last_row(at=now)` and `bank.groups(at=now)` add two columns beside each group: `ready`, whether a row of the group at clock `now` would be predicted, and `age`, `now` less the clock of the group's last row. Without `at=` neither column is there. `ready` judges every gate that reads no feature: `min_weight`, `min_settled_frac`, and a model's own wait for its fit. It reads the weight the group holds after its last row's update, as the next row's own gate would, so it is not decayed to `now`. After a gap of twenty half-lives the next row is predicted from the same stored weight, and `ready` says so. A fit that is a window of clock units (`window_size`) is cut at `now`, so a group whose last row is older than the window reads as not ready, unless `gap_cap` is under `window_size`, which caps how far a gap ages the rows. `age` is a `Float64` on a number clock, an `Int64` on an integer one, and a `Duration` on a `Date`, `Datetime` or `Duration` clock; a `drain_to` moves no group's last row, so it moves no `age`. Some gates are not judged, since no row is given. The gates that read the row's own features are among them: the noise gate under the in-sample form and under `kalman`, `rls`, `lasso` and `glm`, a `garch` input below zero, and a `glm` link's range. The noise gate is judged where its ratio is infinite, as it is at any row of a fit with nothing learned. So are rows held under `embargo` or `label_clock` that a real row at `now` would release, a session column's change, and a `prior_from` parent's prior. Call `bank.predict` with the row to see them. `ready` and `age` change nothing in the bank. To keep the groups that are ready and fresh, filter on both: `bank.last_row(at=now).filter(pl.col("ready") & (pl.col("age") <= bound))`.

**`summary()` and `describe()` track undecayed input totals across every row fed to each group.** Neither changes during `predict`. That is why `summary()` reports `weight_sum` of 100 per stock (100 rows of weight 1), whereas the decayed model's own `weight_sum` is lower. `describe()` classifies nulls, NaNs, infinities, and magnitudes above 1e100 under `unusable_count` rather than `count`.

Each column of `summary()` (all integer counts are `Int64`):

| columns | what they hold |
|---|---|
| `rows_fed` | rows routed to the group |
| `rows_processed` | rows accepted by the model (every feature and the weight usable) |
| `rows_skipped` | rows skipped because a feature or weight was null, NaN, infinite, beyond 1e100, or a nonzero weight below 1e-100 |
| `rows_learned` | rows that moved the fit (positive weight and non-null target); counted on arrival under `embargo`, and on release for a formula target |
| `rows_zero_weight` | rows of weight 0, which receive predictions without learning or advancing the clock |
| `weight_sum` | undecayed sum of accepted row weights (1 per row without a weight column) |
| `clock_min`, `clock_max`, `clock_last` | clock range and latest value, in the clock column's own dtype |
| `session_changes`, `clock_backwards`, `resets` | clock-policy events encountered |
| `solve_failures` | solves that met a singular system or kept the previous fit (returned alone by `bank.solve_failures()`) |
| `refit_given_up` | targets that skipped their initial refit because of `refit_budget` or buffer age (0 on non-refitting specs) |
| `refit_at_room` | `glm`, `expectile`, `multinomial`, `ordinal`, and `tobit` targets whose adaptive refit filled the room `max_state_bytes` gives it before the one-pass fit agreed with the batch fit within a quarter of a standard error; the refit keeps the room and freezes its oldest rows until the two agree, or, under a `half_life`, until the last try's rows fade to 7.5% of their weight (under `glm`'s `"inverse"`, `"power"`, `"identity"`, and `"sqrt"` links, refitting ends there) (0 elsewhere) |
| `labels_missing`, `labels_dropped` | under `label_clock`, rows whose target was never learned because `label_clock` was null or the held row was dropped (0 on other specs) |
| `labels_outside_window` | under `label_clock` with a `window_size`, rows whose label came when the row was already `window_size` old, so never learned (0 on other specs) |
| `n_replaced` | trees or subtrees replaced on drift since the model began (`arf_classifier`, `arf_regressor`, `online_bagging_classifier`, `online_bagging_regressor`, `online_boosting_classifier`, `hat_classifier`, `hat_regressor`, and `hoeffding_tree_classifier` / `hoeffding_tree_regressor` with alternates enabled); null on other specs |
| `n_dropped` | rules dropped on drift since the model began (`amrules`); null on other specs |
| `n_passed_over` | rows an `fm` predicted and did not learn, because a feature was past its bound or a target went on a run past its own; null on other specs |
| `n_recovered` | times a `bocpd`'s likeliest run became one that `prune_below` alone would have dropped, so a break found, or a date moved, by a run `max_break_date_error` kept; null under `max_break_date_error=inf` and on other specs |
| `n_capped` | rows on which a `bocpd`'s `max_state_bytes` dropped a run that `max_break_date_error` would have kept; above 0, a break may be dated by more than that setting allows, and a larger `max_state_bytes` mends it; null where `n_recovered` is |
| `outlier_rows_feature`, `outlier_weight_feature` | under `outlier_threshold`, rows learned at less than their weight because a feature was far out, and the weight taken from them; null where the features are not judged |
| `outlier_rows_target`, `outlier_weight_target` | the same for a target far from its prediction; null where the targets are not judged |
| `settled_frac`, `weight_sum_settled`, `error_inflation`, `support_coef_min` and its feature, `n_coef` | warm-up readings after the last row; `weight_sum_settled` is the steady-state ceiling of `weight_sum`, showing whether `min_weight` is reachable |

## Check memory usage and broken-bank state

Two lightweight checks monitor total state memory and confirm whether a bank can keep running after a refused chunk.

1. **Read `bank.total_bytes()`** for total state bytes across all specs and groups, measured identically to `ModelBank(..., max_total_bytes=...)`. It sums fixed settings-sized state, unread closed groups, and pending readiness warnings. It counts data-grown buffers too: embargo and `label_clock` queues, hard windows, formula-target windows, tree leaves, forest points, sketch centroids, live runs, and start or refit buffers.
2. **Allow for file and heap overhead when choosing caps.** `total_bytes()` counts numerical state payloads rather than process RAM or state file size. Saved state files typically run 0.7× to 2.5× this figure, and live heap usage runs 1.1× to 2.2× it.
3. **Check `bank.is_broken` after any refused chunk.** Most refusals — missing columns, backward clock steps, or an explicit `max_total_bytes` cap refusing a chunk upfront — occur before learning starts and leave `bank.is_broken` as `False`. Fix the input (or drop idle groups with `bank.drop_groups`) and continue.
4. **Reload from your last saved state if `bank.is_broken` is `True`.** A bank becomes broken only if a refusal or panic stops execution partway through learning a chunk, such as a window exceeding its budget under `drift_action="reset"`. Once broken, every further learning, serving, saving, reading (`coef`, `gram`, `summary`, `describe`, `last_row`, `groups`, `closed_groups`, `marginal`, `dependence`, `smoothed_tail`, `audit`, `vector_ar`, `check`, `skip_learned`), and `drop_groups` call raises a `ValueError` naming the original refusal.

By default (`max_total_bytes=None`), a bank warns at half of 1 GiB and at 1 GiB without refusing chunks. Setting `max_total_bytes` refuses chunks whole once exceeded ([Bound a run's memory](bound-memory.md)). In Rust (`rheon-bank`), `bank.total_bytes()` and `bank.is_broken()` provide the same checks, and broken banks return `ErrorKind::Refused` from `fit`, `predict`, `fit_predict`, `save`, `save_bytes`, and `drop_groups` ([Run a bank from Rust](run-a-bank-from-rust.md)).

## Compare banks from different runs in one table

**All four universal tables include every spec by default, with `spec` as the first column, so outputs from separate runs concatenate cleanly.**

1. **Load each saved state file** with `rp.ModelBank.load`.
2. **Stack `coef()`, `summary()`, or `describe()` with plain `pl.concat`,** because their schemas match across specs.
3. **Stack `last_row()` with `how="diagonal_relaxed"`,** filling spec-specific fields with nulls where absent.

This example saves two banks fitted at different half-lives and combines their coefficients and latest rows into shared tables (using `lf` from [Example data](../EXAMPLE-DATA.md)):

```python
from pathlib import Path

# Fit and save two separate banks with different half-lives.
Path("fits").mkdir(exist_ok=True)
for name, half_life in [("fast", 50.0), ("slow", 1000.0)]:
    one = rp.ModelBank([rp.spec.ewridge(name, targets=["y"], features=["x0", "x1"], clock="t",
                                        gap_cap=300.0, half_life=half_life)])
    one.fit(lf)
    one.save(f"fits/{name}.state")

# 1 to 3. Reload every saved bank and stack their inspection tables.
banks = [rp.ModelBank.load(f) for f in sorted(Path("fits").glob("*.state"))]
betas = pl.concat([b.coef() for b in banks])                          # identical schema across specs
last = pl.concat([b.last_row() for b in banks], how="diagonal_relaxed")   # align differing output fields with nulls
for row in betas.pivot("term", index="spec", values="coef").iter_rows(named=True):
    print(row["spec"], " ".join(f"{t} {row[t]:.3f}" for t in ["intercept", "x0", "x1"]))
print(last.columns)
```

```text
fast intercept 0.994 x0 1.936 x1 -1.004
slow intercept 0.993 x0 1.992 x1 -1.007
['spec', 'group', 'pred_y', 'resid_y', 'weight_sum', 'settled_frac', 'withheld_reason', 'coef', 'support_coef']
```

## Key parameters

Filter inspection tables or configure bank memory and thread settings with these core options:

| option | default | effect |
|---|---|---|
| `spec` (on `summary`, `describe`, `last_row`, `groups`) | `None` (all specs) | Restricts the returned Polars frame to one named spec in a multi-spec bank. |
| `at` (on `groups`, `last_row`) | `None` (each group's own `clock_last`) | The clock `ready` and `age` are read at, of the clock column's type. |
| `group` (on `summary`, `describe`, `last_row`) | `None` (all groups) | Restricts the returned table to one group key. |
| `drop` (on `bank.closed_groups`) | `True` | Drains returned closed groups from the bank queue; pass `False` to inspect without clearing them. |
| `max_total_bytes` (on `ModelBank` / `load`) | `None` | Enforces a hard total-state byte cap measured identically to `bank.total_bytes()`; `None` warns at 512 MiB and 1 GiB. |
| `threads` (on `ModelBank` / `load`) | `None` (shared pool) | Sets the thread count for a live or reloaded bank; saved state files do not embed a thread count. |

## Check that it worked

**While no group has been dropped or closed, summing `summary()`'s `rows_fed` across a spec's groups equals `bank.rows_fed`** (400 in the first example), and each group's count matches `bank.groups()`. Whenever `rows_learned` is smaller than `rows_fed`, inspect `rows_skipped`, `rows_zero_weight`, and `describe()`'s `unusable_count` to see why rows were skipped or held.

| what you see | what it means | what to do |
|---|---|---|
| `summary()["weight_sum"]` is larger than the output column's `weight_sum` | `summary()` reports undecayed input weight totals, while output columns report decayed model weight | read `last_row()` for the decayed model `weight_sum` |
| `rows_learned` is smaller than `rows_fed` | rows had null features, zero weights, unusable values, or are still held under `embargo` | inspect `rows_skipped`, `rows_zero_weight`, and `describe()`'s `unusable_count` |
| `bank.is_broken` is `True` and calls raise `ValueError` | a refusal stopped execution mid-chunk, leaving internal state inconsistent | reload the bank from your last saved state file before continuing |
| process RAM or `.state` file size exceeds `bank.total_bytes()` | `total_bytes()` counts numerical state payloads only, excluding heap and file framing | expect heap usage near `1.1×`–`2.2×` and saved files near `0.7×`–`2.5×` of `total_bytes()` |

To read a bank's learned parameters from another language without installing rheon, export plain JSON in [Read a state without this library](read-a-state-without-this-library.md); to audit input faults automatically, run `bank.check()` in [Check a stream's data quality](check-data-quality.md).

## Next steps

Extend this workflow with related guides and references:

- [Read the coefficients](read-the-coefficients.md) — unpack, filter, and pivot `bank.coef()` across grids and groups.
- [Check a stream's data quality](check-data-quality.md) — run `bank.check()` and `bank.audit()` to spot sentinels, nulls, and collinearity.
- [Bound a run's memory](bound-memory.md) — cap bank state with `max_total_bytes` and drop idle groups safely.
- [Save a state](save-a-state.md) — persist and reload bank state cleanly between runs.
