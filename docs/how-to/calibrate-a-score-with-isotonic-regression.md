<!-- kind: how-to -->
# Calibrate a score with isotonic regression

Convert an uncalibrated classifier or ranking score into an out-of-sample probability using `isotonic`, and adapt the calibration automatically when score meaning drifts over time.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for generating synthetic data and saving it to Parquet.
- A score column and a binary target (`1` when the event occurred, `0` otherwise) ordered by [clock](../GLOSSARY.md#time). Any numeric target works, while binary `0`/`1` targets calibrate probabilities. Add a `group` column for per-segment calibration ([Fit one model per group](fit-one-model-per-group.md)).
- Reference documentation for [`rp.spec.isotonic`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.isotonic) and algorithm details in [MODELS.md](../models/regression.md#isotonic--a-monotone-function-of-one-feature).

## Turn the score into a probability

`isotonic` fits the best non-decreasing step function of a single feature via pool-adjacent-violators, matching scikit-learn's `IsotonicRegression`. Every row is calibrated from strictly prior rows, keeping calibrated probabilities out-of-sample.

1. **Pass the binary target in `targets` and the single score column in `features`.** `features` accepts exactly one column.
2. **Round continuous scores in the query before the bank.** Because `isotonic` stores one entry per distinct score value, continuous floats grow state without bound. Rounding via `pl.col("score").round(3)` caps `[0, 1]` scores at 1,001 distinct values. Exceeding `max_state_bytes` (default 256 KB per group) stops the run with an error naming the group.
3. **Set `out_of_bounds="clip"`.** Scores outside the previously seen range then clip to the nearest endpoint instead of returning null with `not_identified` (the default `"nan"`, matching scikit-learn).
4. **Set `increasing=False`** when larger scores correspond to lower probabilities, such as distances.
5. **Run the query and read `pred_<t>`.** Only the first row is null, because no prior rows have been learned yet.

This example generates 20,000 overconfident classifier scores whose true click probability is `0.2 + 0.6 × score²` and calibrates them online:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 20,000 scores whose true event probability follows 0.2 + 0.6 * score^2.
rng = np.random.default_rng(11)
n = 20_000
score = rng.uniform(0.0, 1.0, n)
p_true = 0.2 + 0.6 * score ** 2
clicked = (rng.uniform(0.0, 1.0, n) < p_true).astype(float)
pl.DataFrame({"score": score, "clicked": clicked, "p_true": p_true}).write_parquet("scores.parquet")

# 1-3. Fit isotonic calibration on 3-decimal rounded scores with endpoint clipping.
spec = rp.spec.isotonic("cal", targets=["clicked"], features=["score_r"], out_of_bounds="clip")
out = (
    pl.scan_parquet("scores.parquet")
    .with_columns(score_r=pl.col("score").round(3))
    .rheon.fit_predict([spec])
    .collect()
    .select("score", "clicked", "p_true", pl.col("cal").struct.unnest())
    .with_row_index("row")
)

# 5. Inspect withheld counts and compare final calibrated probabilities with p_true.
print(out.group_by("withheld_reason").len().sort("len"))
print(out.tail(3).select("score", "p_true", "pred_clicked"))
```

```text
shape: (2, 2)
┌─────────────────┬───────┐
│ withheld_reason ┆ len   │
│ ---             ┆ ---   │
│ cat             ┆ u32   │
╞═════════════════╪═══════╡
│ not_identified  ┆ 1     │
│ null            ┆ 19999 │
└─────────────────┴───────┘
shape: (3, 3)
┌──────────┬──────────┬──────────────┐
│ score    ┆ p_true   ┆ pred_clicked │
│ ---      ┆ ---      ┆ ---          │
│ f64      ┆ f64      ┆ f64          │
╞══════════╪══════════╪══════════════╡
│ 0.16447  ┆ 0.21623  ┆ 0.205845     │
│ 0.673491 ┆ 0.472154 ┆ 0.466981     │
│ 0.258865 ┆ 0.240207 ┆ 0.226519     │
└──────────┴──────────┴──────────────┘
```

At a raw score of `0.16`, the true click probability sits near `0.22` rather than `0.16`, and `isotonic` calibrates it within `0.015` (`0.206`).

## Keep the calibration current when the score drifts

Without a window or decay, all historical observations carry equal weight, so calibration adapts slowly if score semantics shift.

1. **Pass `window_rows` or `window_size`** to fit exclusively on the most recent rows or clock span. A window simultaneously bounds state size.
2. **Or pass `half_life`** to decay older rows exponentially. State still keeps every distinct score seen, so rounding scores (step 2 of [Turn the score into a probability](#turn-the-score-into-a-probability)) remains necessary to bound memory.

This example shifts true click probability downward by `0.15` at row 10,000, comparing undecayed `isotonic`, a 2,000-row sliding window, and a 1,000-row half-life:

```python
# Reuse rounded scores and drop true click probability by 0.15 halfway through.
rng = np.random.default_rng(12)
p2 = np.where(np.arange(n) < n // 2, 0.2 + 0.6 * score ** 2, 0.05 + 0.6 * score ** 2)
clicked2 = (rng.uniform(0.0, 1.0, n) < p2).astype(float)
pl.DataFrame({"score": score.round(3), "clicked": clicked2, "p_true": p2}).write_parquet("drift.parquet")

# 1 & 2. Compare undecayed calibration, window_rows=2000, and half_life=1000.
specs = [
    rp.spec.isotonic("every_row", targets=["clicked"], features=["score"], out_of_bounds="clip"),
    rp.spec.isotonic("last_2000", targets=["clicked"], features=["score"], out_of_bounds="clip", window_rows=2_000),
    rp.spec.isotonic("hl_1000", targets=["clicked"], features=["score"], out_of_bounds="clip", half_life=1000),
]
o = pl.scan_parquet("drift.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# Measure mean absolute error against p_true before the drift and after adaptation.
for s in ("every_row", "last_2000", "hl_1000"):
    e = (o[s].struct.field("pred_clicked") - o["p_true"]).abs()
    print(f"{s}: rows 8,000 to 9,999 {e.filter(o['row'].is_between(8_000, 9_999)).mean():.4f}, rows from 15,000 {e.filter(o['row'] >= 15_000).mean():.4f}")
```

```text
every_row: rows 8,000 to 9,999 0.0132, rows from 15,000 0.0843
last_2000: rows 8,000 to 9,999 0.0281, rows from 15,000 0.0239
hl_1000: rows 8,000 to 9,999 0.0248, rows from 15,000 0.0215
```

Before the shift, keeping every row achieves the lowest error (`0.0132`). After the shift, undecayed calibration stays over `0.08` off (`0.0843`) while `last_2000` (`0.0239`) and `hl_1000` (`0.0215`) track the new curve—trading slightly higher variance on stable stretches for rapid drift recovery.

## Key parameters

Control monotonicity, boundary handling, adaptation speed, and state memory on `rp.spec.isotonic` with these six parameters:

| parameter | default | effect |
|---|---|---|
| `increasing` | `True` | Fit a non-decreasing step function (`True`) or a non-increasing one (`False`, such as for distances). |
| `out_of_bounds` | `"nan"` | Withhold scores outside the seen feature range (`"nan"`) or clip them to the nearest endpoint (`"clip"`). |
| `y_min`, `y_max` | `None` | Optional lower and upper bounds clamping fitted predictions (for example, `0.0` and `1.0`). |
| `window_rows`, `window_size` | `None` | Hard trailing window in rows or clock units so calibration tracks drifting score distributions and caps state size. |
| `half_life` | `None` (no decay) | Exponential decay half-life in rows or clock units; keeps all distinct score values unless paired with a window. |
| `max_state_bytes` | `262144` (256 KB) | Per-group byte limit for stored score points; exceeding it refuses the run until scores are rounded or windowed. |

## Check the result

**Compare calibrated probabilities against raw scores with `rp.eval.classification_metrics` and `rp.eval.reliability_bins`.** Expected calibration error (`ece`) and Brier score should drop sharply while ROC AUC stays nearly unchanged because monotone transforms preserve score rank order:

```python
# Exclude the first 2,000 warm-up rows and compare raw scores against calibrated probabilities.
late = out.filter(pl.col("row") >= 2_000)
for col in ("score", "pred_clicked"):
    m = rp.eval.classification_metrics(late, pred=col, target="clicked").row(0, named=True)
    print(f"{col}: ece {m['ece']:.4f}, brier {m['brier']:.4f}, roc_auc {m['roc_auc']:.4f}")
print(rp.eval.reliability_bins(late, pred="pred_clicked", target="clicked", bins=5).select("bin_lo", "bin_hi", "n", "mean_pred", "mean_actual"))
```

```text
score: ece 0.1372, brier 0.2316, roc_auc 0.7107
pred_clicked: ece 0.0125, brier 0.2082, roc_auc 0.7087
shape: (5, 5)
┌────────┬────────┬──────┬───────────┬─────────────┐
│ bin_lo ┆ bin_hi ┆ n    ┆ mean_pred ┆ mean_actual │
│ ---    ┆ ---    ┆ ---  ┆ ---       ┆ ---         │
│ f64    ┆ f64    ┆ i64  ┆ f64       ┆ f64         │
╞════════╪════════╪══════╪═══════════╪═════════════╡
│ 0.0    ┆ 0.2    ┆ 2577 ┆ 0.177833  ┆ 0.200621    │
│ 0.2    ┆ 0.4    ┆ 7490 ┆ 0.281833  ┆ 0.288251    │
│ 0.4    ┆ 0.6    ┆ 4036 ┆ 0.477743  ┆ 0.464321    │
│ 0.6    ┆ 0.8    ┆ 3326 ┆ 0.672163  ┆ 0.66386     │
│ 0.8    ┆ 1.0    ┆ 571  ┆ 0.831233  ┆ 0.768827    │
└────────┴────────┴──────┴───────────┴─────────────┘
```

ROC AUC dips slightly (`0.7107` to `0.7087`) because a step function assigns identical probabilities to scores pooled into the same plateau, creating ties.

| what you see | what it means | what to do |
|---|---|---|
| `pred_<t>` is null with `not_identified` at extreme scores | score falls outside the learned range under `out_of_bounds="nan"` | set `out_of_bounds="clip"` |
| error saying group state exceeds `max_state_bytes` | score column has too many unique values | round scores in the query or add a sliding window |
| `ece` low overall but high on recent rows | score calibration drifted over time | add `window_rows`, `window_size`, or `half_life` |
| calibrated probability drops as raw score rises | spec sets `increasing=False` | leave `increasing` at its default (`True`) |
| true curve rises and then falls | monotone regression cannot bend back downward | use a spline basis in a linear model ([Fit a curve with splines](fit-a-curve-with-splines.md)) |

For smooth non-monotone curves or multi-feature calibration, switch to splines ([Fit a curve with splines](fit-a-curve-with-splines.md)) or logistic `glm` ([Fit a generalized linear model](fit-a-generalized-linear-model.md)). To monitor calibration directly on an existing linear or logistic model without a second stage, see [Check the scale of a model's predictions](check-the-scale.md).

## Next steps

Extend this workflow with related guides and references:

- [Check the scale of a model's predictions](check-the-scale.md) — audit linear and logistic probability calibration online with Wald and Spiegelhalter tests.
- [Fit a curve with splines](fit-a-curve-with-splines.md) — fit smooth nonlinear curves when monotonicity does not hold.
- [`isotonic` reference](../models/regression.md#isotonic--a-monotone-function-of-one-feature) — pool-adjacent-violators equations, `closed` boundaries, and memory bounds.
- [`isotonic` output fields](../OUTPUTS.md#isotonic) — every prediction, residual, and withholding field emitted by `isotonic`.
