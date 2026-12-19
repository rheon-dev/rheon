<!-- kind: how-to -->
# Start from a prior fit

Shrink an `ewridge` fit toward prior coefficients instead of zero, using either a static vector (`coef_prior=[[...]]`) or a row-varying `List(Float64)` column (`coef_prior="col"`). With a static vector, `ridge_scale` decides whether that pull fades as new rows arrive or lasts permanently.

Three guides cover `ewridge`'s prior and shrinkage options:

| goal | setting | guide |
|---|---|---|
| start from a static vector or a row-varying `List(Float64)` column | `coef_prior` (with `ridge_scale` or `prior_weight`) | this page |
| shrink each group toward a live parent spec in the same model bank | `prior_from` and `prior_weight` | [Shrink each group's fit toward a parent](shrink-each-groups-fit-toward-a-parent.md) |
| blend each new session's moments with a long-run slow twin | `session_shrink` and `long_half_life` | [Blend each session with the long run](blend-each-session-with-the-long-run.md) |

## Prerequisites

Prepare the following before configuring a prior:

- rheon, Polars, and NumPy installed (each script writes its own synthetic Parquet file).
- An `ewridge` [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads). For a fading static prior, use one ridge value and one feature set, because `ridge_scale="sum"` is refused beside a grid of `ridge` values or feature sets, beside `standardize`, and beside `window_size`.
- Either a static prior vector per target in the features' original units (intercept leading, then features in order, length `len(features) + 1` with an intercept) or a `List(Float64)` column in the stream. From a single-spec, single-group, single-half-life bank, `[yesterday_bank.coef().filter(pl.col("target") == "y")["coef"].to_list()]` returns the static vector for target `y` in the required order.

See [`rheon.spec.ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge) for complete definitions of `ridge`, `ridge_scale`, `coef_prior`, `prior_weight`, and `prior_include_intercept`, and [`ewridge`'s update](../models/regression.md#the-update) for the exact normal equations of every [solve](../GLOSSARY.md#fitting-a-model).

## Start from a belief that fades

Use a fading prior to start at yesterday's fit and let today's rows take over.

1. **Pass the static prior to `coef_prior`**, such as `coef_prior=[[0.5, 2.0]]` for one target with an intercept and one feature.
2. **Set `ridge_scale="sum"`.** The model scales `ridge` by the product of every decay applied so far and adds it on the sum scale, matching [`rls`](../models/regression.md#rls--recursive-least-squares). Its pull fades as new observations accumulate, and it shrinks every coefficient, including the intercept.
3. **Set `ridge` to the prior's starting strength.** On unit-scale features, `ridge` weighs roughly as heavily at row 1 as `ridge` rows agreeing with `coef_prior`, rows of the stream's mean weight, so the same `ridge` serves weights in any unit. Because each decay step scales the prior down while new observations arrive, its influence halves every half-life.

## Hold the fit near a belief for good

Use a permanent prior to anchor slopes near `coef_prior` (or near zero without one) regardless of sample size.

1. **Pass the static prior to `coef_prior` and keep the default `ridge_scale="mean"`.** Because the [Gram](../GLOSSARY.md#fitting-a-model) stores normalized means, `"mean"` adds a fixed per-observation penalty that never fades. Under `"mean"`, the intercept stays unpenalized and its entry in `coef_prior` is ignored.
2. **Set `ridge` to the desired penalty strength** in the features' squared units.

## Compare a prior that fades with one that lasts

Fit today's stream (true slope `2.2`) three ways: without a prior, with yesterday's slope `2.0` as a fading prior, and with the same prior held permanently. Every spec solves on every row with `min_weight=0` so predictions begin at row 1:

<details>
<summary>Generate synthetic input data (<code>today_prior.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate today's stream (y = 0.5 + 2.2 * x + noise); yesterday's fit was 0.5 + 2.0 * x.
rng = np.random.default_rng(11)
n = 2_000
x = rng.standard_normal(n)
y = 0.5 + 2.2 * x + 1.0 * rng.standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": y}).write_parquet("today_prior.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Compare no prior, a fading sum-scale prior, and a permanent mean-scale prior (each ridge=20).
yesterday = [[0.5, 2.0]]   # one list per target: [intercept, slope]
common = dict(targets=["y"], features=["x"], clock="t", gap_cap=10.0, half_life=500.0,
              coef_every=0, max_rows_between_solves=1, min_weight=0)
specs = [
    rp.spec.ewridge("no_prior", **common),
    rp.spec.ewridge("fading", coef_prior=yesterday, ridge_scale="sum", ridge=20.0, **common),
    rp.spec.ewridge("lasting", coef_prior=yesterday, ridge=20.0, **common),
]
out = pl.scan_parquet("today_prior.parquet").rheon.fit_predict(specs).collect()

# Compare each fit's slope trajectory and MSE over the first 20 rows.
print("today's slope 2.2, yesterday's 2.0")
for spec in specs:
    fields = out[spec["name"]].struct.unnest()
    s = fields["coef"].list.get(1)
    first = float(((fields["pred_y"] - out["y"]) ** 2).head(20).mean())
    print(f"{spec['name']}: slope after 3 rows {s[2]:.2f}, 50 rows {s[49]:.2f}, 2,000 rows {s[-1]:.2f}; error over the first 20 rows {first:.2f}")
```

```text
today's slope 2.2, yesterday's 2.0
no_prior: slope after 3 rows 2.47, 50 rows 2.20, 2,000 rows 2.19; error over the first 20 rows 1.26
fading: slope after 3 rows 2.02, 50 rows 2.13, 2,000 rows 2.19; error over the first 20 rows 0.97
lasting: slope after 3 rows 2.01, 50 rows 2.01, 2,000 rows 2.01; error over the first 20 rows 1.08
```

Without a prior, early slopes are noisy (`2.47` after 3 rows). The fading prior opens near `2.0` and moves to `2.19` as today's rows dominate. The permanent prior locks the slope at `2.01`, because `ridge=20` on the mean scale outweighs unit-variance rows twenty to one and moves only `0.2/21` off the prior.

## Shrink toward a row-varying prior column

When the prior changes from row to row — for example, coefficients exported by an external model or a prior-stage spec — pass a `List(Float64)` column name to `coef_prior` paired with `prior_weight`. If the parent spec can run inside the same model bank, prefer `prior_from` ([Shrink each group's fit toward a parent](shrink-each-groups-fit-toward-a-parent.md)).

**A row's column value is treated as the prior after that row, so it never leaks into that row's own prediction.** Under `embargo`, `label_clock`, or a forward-looking formula target, the bank captures each held row's own `coef_prior` vector beside its features (8 bytes per float, counted toward `max_held_rows` and byte limits). When the delay clears and that row releases, the model learns it with its own captured prior rather than the releasing row's newer prior.

**A row's column value also carries earlier rows' targets when an upstream fit learns with no delay.** Under a fixed delay for every row, those targets are already known when the row learns. Under a row-varying `label_clock`, they might not be. A row whose label arrives after 1 unit learns before an earlier row whose label arrives after 40, yet its prior value already reflects that earlier label. Under `label_clock`, rheon therefore applies a row's prior only when no earlier row in any group has a later label time. Every other row learns with the active prior already in place, so the prior trails by up to the longest delay. Under a fixed delay, every row's prior applies normally.

1. **Provide a `List(Float64)` column in the input stream.** Each non-null row holds `len(features) + 1` floats when `fit_intercept=True` (intercept leading, then features in `features` order), or `len(features)` without an intercept. Multi-target specs accept either one vector per target concatenated (`len(targets)` times that width) or one vector broadcast across all targets. Null rows skip prior shrinkage on that row.
2. **Set `coef_every=0` on any prior-stage spec producing that column.** Otherwise `ewridge` writes `coef` only on each group's final row of every chunk, making the second stage depend on chunk boundaries.
3. **Pass `coef_prior="<col>"` and a positive `prior_weight` to `ewridge`.** Under `standardize=False`, `prior_weight` counts rows of a unit-variance feature. Under `standardize=True`, it counts rows consistently across every feature scale. Set `prior_include_intercept=False` to shrink only the slopes.
4. **Keep `prior_from`, `feature_sets`, and `evidence=True` off.** Column priors compose with `standardize`, `window_size`, linear `constraints`, and slope bounds (`coef_min`, `coef_max`, `coef_sum`), while `min_weight` defaults to `0` under an active prior.

Write a first-stage spec's `coef` column lazily to Parquet and feed it into a second-stage spec under a 10-unit embargo, reusing `today_prior.parquet`:

```python
# 1 and 2. Run a first-stage spec with coef_every=0 so every ready row writes a List(Float64) prior.
upstream = rp.spec.ewridge(
    "upstream", targets=["y"], features=["x"], clock="t", gap_cap=10.0,
    half_life=500.0, embargo=10.0, coef_every=0,
)
(
    pl.scan_parquet("today_prior.parquet")
    .rheon.fit_predict([upstream])
    .with_columns(prior_coef=pl.col("upstream").struct.field("coef"))
    .drop("upstream")
    .sink_parquet("prior_col.parquet")
)

# 3. Shrink a second-stage spec toward that column under the same 10-unit embargo.
dynamic = rp.spec.ewridge(
    "dynamic", targets=["y"], features=["x"], clock="t", gap_cap=10.0,
    half_life=500.0, embargo=10.0,
    coef_prior="prior_coef", prior_weight=20.0, prior_include_intercept=True,
)
dynamic_out = pl.scan_parquet("prior_col.parquet").rheon.fit_predict([dynamic]).collect()
```

Every row buffered in `dynamic`'s embargo keeps the `prior_coef` vector captured at prediction time and learns with it once the 10-unit embargo expires.

## Key parameters

Control static priors, fading versus permanent shrinkage, row-varying prior columns, and intercept pooling on `rp.spec.ewridge` with these six parameters:

| parameter | default | effect |
|---|---|---|
| `coef_prior` | `None` | Static `list[list[float]]` (one vector per target, intercept leading) or a `List(Float64)` column name for row-varying priors. |
| `ridge_scale` | `"mean"` | Static prior persistence: `"sum"` lets the prior fade with decay (and penalizes the intercept), while `"mean"` holds slopes near it permanently. |
| `ridge` | `None` (variance-relative `1e-6 * c_ii` under `"mean"`; `1e-6` under `"sum"` or `standardize=True`) | Strength of a static `coef_prior` (in rows of unit-variance data under `"sum"`, or per-observation feature squared units under `"mean"`). |
| `prior_weight` | `None` | Strength (in rows of data) of a row-varying column `coef_prior`; required with a column prior and refused without one (or `prior_from`). |
| `prior_include_intercept` | `True` | Whether `prior_weight` shrinks the intercept alongside slopes (`False` shrinks slopes only). |
| `coef_every` (prior spec) | `None` (chunk end) | Set `coef_every=0` on any prior-producing spec emitting `coef` so downstream column priors stay chunk-invariant. |

## Check the result

**Inspect coefficient paths with `coef_every=0`**, which writes `coef` on every row. A fading static prior opens at `coef_prior` and converges to the unpenalized fit. A permanent prior stays anchored near `coef_prior`. A column prior pulls early or low-weight fits toward the column's values without shifting predictions on the row that supplied each vector.

| what you see | what it means | what to do |
|---|---|---|
| fit never leaves a static prior | `ridge_scale` is `"mean"`, so the penalty never fades | set `ridge_scale="sum"` |
| static prior barely moves early rows | `ridge` is tiny beside the rows' weight | increase `ridge` to the prior's weight in rows |
| intercept ignores its static prior | `"mean"` leaves the intercept unpenalized | set `ridge_scale="sum"` to penalize the intercept |
| `ValueError` naming `ridge_scale` | `"sum"` paired with `standardize`, a `ridge` or `feature_sets` grid, or `window_size` | use one ridge value and one feature set, without `standardize` or `window_size` |
| `ValueError` naming `coef_prior` | wrong vector count or length, non-finite entry, missing `prior_weight`, or paired with `prior_from` | pass finite static vectors (`len(features) + 1` with intercept), or a `List(Float64)` column name with `prior_weight` and no `prior_from` |
| column prior shifts across chunk sizes | the prior-producing spec omitted `coef_every=0`, emitting `coef` only at chunk ends | set `coef_every=0` on the prior-producing spec |

When the prior comes from a pooled parent spec inside the same model bank, prefer `prior_from` over exporting a column ([Shrink each group's fit toward a parent](shrink-each-groups-fit-toward-a-parent.md)). When you want each new session to blend automatically with a slow long-run twin, use `session_shrink` ([Blend each session with the long run](blend-each-session-with-the-long-run.md)).

## Next steps

Extend this workflow with related guides and references:

- [Shrink each group's fit toward a parent](shrink-each-groups-fit-toward-a-parent.md) — shrink child groups toward a live parent spec in the same bank with `prior_from`.
- [Blend each session with the long run](blend-each-session-with-the-long-run.md) — blend fresh session fits with a slow long-run twin using `session_shrink`.
- [Read the coefficients](read-the-coefficients.md) — extract prior vectors from a fitted bank with `bank.coef()` and `coef_every=0`.
- [`ewridge` update equations](../models/regression.md#the-update) — exact normal equations for `ridge_scale="sum"`, `"mean"`, and `prior_weight`.
