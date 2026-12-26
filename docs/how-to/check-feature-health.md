<!-- kind: how-to -->
# Check the health of a model's features

Use this guide when fitting a linear model on a stream whose feature feeds can freeze, drift in level, or change distribution silently. You will monitor each feature's spread and mean with `emit_feature_health`, detect distribution-shape shifts with rolling two-sample Kolmogorov-Smirnov tests, and catch feed failures long before regression coefficients diverge.

## Prerequisites

Before running these steps, make sure you have:

- rheon installed with Polars, plus NumPy for generating the example streams.
- A linear [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) with features (such as `rls` or `ewridge`) that supports `emit_feature_health` ([What each costs, and which models take it](../DIAGNOSTICS.md#what-each-costs-and-which-models-take-it)).
- Either a decaying fit (finite `half_life` or `window_size`) or an explicit finite `feature_health_half_life`. `emit_feature_health` is refused when its memory spans the entire stream without decay.

## Watch each feature's spread and level

A frozen feed carried forward by an as-of join stays numeric on every row, so residuals alone may not reveal the failure immediately. Meanwhile the fit sees zero variation in that column and learns nothing of its slope. `rls` with a prior (`delta` above 0) lets the coefficient drift and eventually blow up. `emit_feature_health` compares each feature's spread and mean at the model's memory against a reference memory four times longer ([Are its features healthy?](../DIAGNOSTICS.md#are-its-features-healthy)).

1. **Enable `emit_feature_health=True` on the spec.** Each row gains `spread_ratio_<feature>` and `mean_shift_<feature>` per feature, evaluated before the row is learned. Healthy features stay near `1` and `0`.
2. **Run the query.**
3. **Flag rows where `spread_ratio_<feature>` leaves `[0.5, 2]`** or where `|mean_shift_<feature>|` exceeds `0.3`. At `half_life=200`, clean features never crossed `[0.5, 2]`, and every 1-sigma level shift crossed `0.3` within 190 rows.
4. **Inspect the first flagged row per feature.** Under `embargo`, feature-health metrics lag the raw feed by the embargo because rows fold into feature trackers only upon release.

This script freezes `x1` at its row-299 value for 3,000 rows, fits `rls` with a prior, and compares when `spread_ratio_x1` flags the freeze against when `rls`'s slope on `x1` diverges:

<details>
<summary>Generate synthetic input data (<code>feed.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 3,500 rows of y = x0 + 0.5 x1 + noise where x1 freezes between rows 300 and 3,300.
rng = np.random.default_rng(3)
n = 3_500
t = np.arange(n, dtype=float)
x0, x1 = rng.standard_normal((2, n))
y = x0 + 0.5 * x1 + 0.2 * rng.standard_normal(n)
# Simulate a stale carried-forward feed on x1 from row 300 through row 3,299.
held = (t >= 300) & (t < 3_300)
pl.DataFrame({"t": t, "x0": x0, "x1": np.where(held, x1[299], x1), "y": y}).write_parquet("feed.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

feed = pl.scan_parquet("feed.parquet")

# 1 and 2. Fit RLS with per-row coefficients and feature-health diagnostics.
model = rp.spec.rls(
    "m", targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0, half_life=20.0,
    delta=1.0,  # a prior, which decays; left out, the slope stays where it was
    coef_every=0,  # emit coefficients on every row
    emit_feature_health=True,  # spread_ratio_x0, spread_ratio_x1, mean_shift_x0, mean_shift_x1
)
out = feed.rheon.fit_predict([model]).rheon.unnest([model]).collect()

# 3 and 4. Compare when spread_ratio_x1 flags the freeze vs. when coef_y_x1 diverges past 1.
quiet = out.filter((pl.col("t") >= 300) & (pl.col("spread_ratio_x1") < 0.5))["t"].min()
wound = out.filter((pl.col("t") >= 300) & (pl.col("coef_y_x1").abs() > 1.0))["t"].min()
print(f"x1 held from row 300; its spread_ratio fell below 0.5 at row {quiet:.0f}")
print(f"rls's coefficient on x1 (0.5 in the data) passed 1 at row {wound:.0f}")
for row, ratio, coef in out.filter(pl.col("t").is_in([299.0, quiet, 1_000.0, wound, 3_299.0])).select("t", "spread_ratio_x1", "coef_y_x1").iter_rows():
    print(f"  row {row:>5.0f}: spread_ratio_x1 {ratio:.3f}, coefficient on x1 {coef:.3g}")
```

```text
x1 held from row 300; its spread_ratio fell below 0.5 at row 358
rls's coefficient on x1 (0.5 in the data) passed 1 at row 1352
  row   299: spread_ratio_x1 0.891, coefficient on x1 0.492
  row   358: spread_ratio_x1 0.499, coefficient on x1 0.332
  row  1000: spread_ratio_x1 0.000, coefficient on x1 0.333
  row  1352: spread_ratio_x1 0.000, coefficient on x1 1.23
  row  3299: spread_ratio_x1 0.000, coefficient on x1 -4.61e+13
```

`spread_ratio_x1` drops below `0.5` at row 358 — just 2.9 half-lives after the freeze starts. At that point, the slope on `x1` has drifted only to `0.33`, still looking superficially plausible. The slope does not cross `1` until row 1,352 (52.6 half-lives later), before exploding by row 3,299. Feature health flags the fault nearly a thousand rows before the fit destabilizes.

## Test whether a feature's shape moved

A feature can keep its exact mean and variance while changing distribution — for instance, when a continuous quote quantizes onto whole ticks or a sensor saturates. Because `spread_ratio` and `mean_shift` inspect only the first two moments, they stay silent. A rolling two-sample Kolmogorov-Smirnov (KS) test compares the entire empirical distribution of older rows against recent rows.

1. **Set `feature_ks_window_rows=W` and `feature_ks_recent_rows=R`** (bounded by `max_state_bytes`). Each row gains `ks_stat_<feature>` and `ks_p_<feature>`, testing the `W − R` older rows against the newest `R` rows before learning the current row. Both fields stay null until `W` positive-weight rows arrive. This check works independently of `emit_feature_health` and also runs under `half_life=inf`.
2. **Run the query.**
3. **Flag rows where `ks_p_<feature>` drops below `0.01`.** Note that KS assumes independent rows, so highly persistent features (such as an AR(1) at `0.9`) can cross `0.01` on half their rows or more. See [Are its features healthy?](../DIAGNOSTICS.md#are-its-features-healthy) and the `rheon.spec` docstring for measured rates.

This script switches `x1` at row 3,000 from a standard normal to a coin flip of `−1` and `+1` with identical mean (`0`) and variance (`1`), comparing KS flags against spread and level flags:

```python
# Switch x1 at row 3,000 from N(0, 1) to a +/-1 coin flip (same mean and variance, new shape).
rng = np.random.default_rng(5)
n = 6_000
x0, x1 = rng.standard_normal((2, n))
x1[3_000:] = rng.choice([-1.0, 1.0], n - 3_000)
y = x0 + 0.5 * x1 + 0.2 * rng.standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": y}).write_parquet("shape.parquet")

# 1 and 2. Combine spread/level health with a rolling KS test (400 older rows vs. 200 recent rows).
model = rp.spec.ewridge(
    "m", targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0, half_life=200.0,
    emit_feature_health=True, feature_ks_window_rows=600, feature_ks_recent_rows=200,
)
out = pl.scan_parquet("shape.parquet").rheon.fit_predict([model]).rheon.unnest([model]).collect()

# 3. Tally shape, spread, and level flags before, across, and after the transition at row 3,000.
stretch = pl.when(pl.col("t") < 3_000).then(pl.lit("600-2999")).when(pl.col("t") < 3_600).then(pl.lit("3000-3599")).otherwise(pl.lit("3600-5999"))
for f in ("x0", "x1"):
    flags = out.filter(pl.col("t") >= 600).group_by(stretch.alias("rows"), maintain_order=True).agg(
        shape=(pl.col(f"ks_p_{f}") < 0.01).sum(),
        spread=((pl.col(f"spread_ratio_{f}") < 0.5) | (pl.col(f"spread_ratio_{f}") > 2.0)).sum(),
        level=(pl.col(f"mean_shift_{f}").abs() > 0.3).sum(),
    )
    for rows, shape, spread, level in flags.iter_rows():
        print(f"{f} rows {rows:>9}: shape {shape:>3}, spread {spread}, level {level}")
```

```text
x0 rows  600-2999: shape   0, spread 0, level 0
x0 rows 3000-3599: shape   0, spread 0, level 0
x0 rows 3600-5999: shape   0, spread 0, level 0
x1 rows  600-2999: shape   0, spread 0, level 0
x1 rows 3000-3599: shape 417, spread 0, level 0
x1 rows 3600-5999: shape  32, spread 0, level 0
```

Spread and level flags never fire on `x1`. Meanwhile, KS flags 417 of the 600 transition rows (starting at row 3,066) while the window straddles both distributions. Once the entire 600-row window holds the coin-flip regime, KS returns to baseline false alarms (`32` of `2,400`, or `1.3%`). Because KS flags the transition rather than staying permanently elevated, inspect the flagged window directly.

## Fix a feature that went wrong

Respond according to which diagnostic fired:

| flag triggered | root cause | action |
|---|---|---|
| `spread_ratio_<feature>` below `0.5` | feed froze and carried forward stale values | null stale observations older than their sampling interval in Polars before the bank ([Constant and frozen features](../DATA-QUALITY.md#constant-and-frozen-features)), or switch to `ewridge` whose constant ridge prevents blow-ups |
| sustained large `\|mean_shift_<feature>\|` | feature level shifted to a new regime | refit from the flagged row as in [Detect a break](detect-a-break.md#date-a-break-with-a-test-run-once), because slopes fitted at the old level may no longer apply |

## Key parameters

Control spread, level, and rolling distribution-shape monitoring with these core feature-health parameters:

| parameter | default | effect |
|---|---|---|
| `emit_feature_health` | `False` | Emits `spread_ratio_<feature>` and `mean_shift_<feature>` before each row is learned. |
| `feature_health_half_life` | model's `half_life` | Short-horizon decay for spread and level ratios against a reference memory four times longer; required when model memory is unbounded. |
| `feature_ks_window_rows` | `None` | Total positive-weight rows held per feature for the rolling two-sample KS shape test (emits `ks_stat_<feature>` and `ks_p_<feature>`). |
| `feature_ks_recent_rows` | `None` | Number of newest rows in the KS window compared against the older `feature_ks_window_rows - feature_ks_recent_rows` rows. |
| `feature_ks_window_size` | `None` | The clock form of the window: a span of clock units, or a duration on a temporal clock, in place of `feature_ks_window_rows`. Adds `ks_n_ref` and `ks_n_recent`, the two samples' sizes. |
| `feature_ks_recent_span` | `None` | The clock form's recent span: the rows of age under it are tested against the rest of `feature_ks_window_size`. |
| `max_state_bytes` | `256 KiB` | Per-group state cap that bounds buffered KS window rows alongside model state. |

## Check that it worked

Re-run the query after cleaning the input and verify that `spread_ratio_<feature>` stays inside `[0.5, 2]` and the affected coefficient stays stable across the repaired stretch.

| what you see | what it means | what to do |
|---|---|---|
| `\|mean_shift\| > 0.3` on several percent of rows for a slow feature | persistent features wander naturally (an AR(1) at `0.95` crossed `0.3` on `6%` of rows) | loosen the threshold to `0.5` (crossed on only `0.03%` of rows for that AR(1)) |
| flag appears after the feed failure began | fields decay at `feature_health_half_life` (defaulting to the model's half-life) and lag by `embargo` (freezing at row 1,500 at `half_life=20` flagged at row 1,547, or 1,646 under a 100-row embargo) | expect the decay lag and subtract `embargo` when dating the outage |
| spec refuses `emit_feature_health` | model memory is unbounded (`half_life=inf` without `window_size`), leaving no short-vs-long contrast | pass a finite `feature_health_half_life`, or set a finite `half_life` or `window_size` |

To inspect null rates, constant columns, and extreme values before fitting a regression, switch to `audit` in [Check a stream's data quality](check-data-quality.md); to detect breaks in target residuals rather than feature feeds, use [Detect a break](detect-a-break.md).

## Next steps

Extend this workflow with related guides and references:

- [Check a stream's data quality](check-data-quality.md) — audit null counts, constant streams, and extreme values with `rp.spec.audit`.
- [Detect a break](detect-a-break.md) — monitor residual breaks and trigger automatic resets when relationships shift.
- [Are its features healthy?](../DIAGNOSTICS.md#are-its-features-healthy) — formulas, false-alarm rates, and supported models.
- [Constant and frozen features](../DATA-QUALITY.md#constant-and-frozen-features) — cleaning stale carried-forward values before the bank.
