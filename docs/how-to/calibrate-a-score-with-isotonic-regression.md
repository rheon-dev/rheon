<!-- kind: how-to -->
# Calibrate a score with isotonic regression

This how-to is for anyone whose classifier or ranking gives a score that
orders the rows well but is not a probability. It fits `isotonic` to the
score and the target, so each row reads the probability the rows before it
give its score, and it keeps that calibration current when the score's
meaning drifts.

## Prerequisites

These steps need the library and a score with the event it scores:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- A score column and a target column of 1 where the event happened and 0
  where it did not, one row an event in [clock](../GLOSSARY.md#time) order.
  Any target works, but a target of 0 and 1 makes the fit a probability. For one calibration per segment, give
  the spec a `group` column, as [Fit one model per
  group](fit-one-model-per-group.md) shows.
- The parameters of
  [`rp.spec.isotonic`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.isotonic),
  which its docstring defines. Its entry in
  [MODELS.md](../MODELS.md#isotonic--a-monotone-function-of-one-feature)
  gives the fit and its cost.

## Turn the score into a probability

`isotonic` fits the best function of the score that never falls as the
score rises, by pool-adjacent-violators, the fit scikit-learn's
`IsotonicRegression` makes. Each row reads the fit of the rows before it,
so its own target is never in its own probability.

1. **Name the target in `targets` and the score in `features`.** `features`
   takes exactly one column.
2. **Round the score in the query.** The state holds each distinct score
   once, and a continuous score never repeats. `pl.col("score").round(3)`
   keeps at most 1,001 values between 0 and 1, and a run whose state would
   pass `max_state_bytes` (256 KB by default) stops with an error naming
   the group.
3. **Give `out_of_bounds="clip"`.** A score beyond the range of the scores
   learned then reads the fit at the nearer end. The default, `"nan"`,
   withholds it as `not_identified`, as scikit-learn does.
4. **Give `increasing=False`** where a higher score means a lower
   probability, such as a distance.
5. **Run the query, and read `pred_<t>`.** Only the first row is null:
   nothing before it has been learned.

This code draws 20,000 scores from an overconfident classifier, whose true
probability rises from 0.2 to 0.8 where the score runs from 0 to 1, and
calibrates them:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 20,000 scores whose true probability is 0.2 + 0.6 * score squared.
rng = np.random.default_rng(11)
n = 20_000
score = rng.uniform(0.0, 1.0, n)
p_true = 0.2 + 0.6 * score ** 2
clicked = (rng.uniform(0.0, 1.0, n) < p_true).astype(float)
pl.DataFrame({"score": score, "clicked": clicked, "p_true": p_true}).write_parquet("scores.parquet")

# 1 to 3. The target on the score rounded to 3 places, clipped at the ends.
spec = rp.spec.isotonic("cal", targets=["clicked"], features=["score_r"], out_of_bounds="clip")
out = (
    pl.scan_parquet("scores.parquet")
    .with_columns(score_r=pl.col("score").round(3))
    .rheon.fit_predict([spec])
    .collect()
    .select("score", "clicked", "p_true", pl.col("cal").struct.unnest())
    .with_row_index("row")
)

# 5. Why rows are null, and the calibrated probability on the last three rows.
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

A score of 0.16 means a probability of a click near 0.22, not 0.16, and the
calibrated probability is within 0.015 of it.

## Keep the calibration current when the score drifts

Without a decay or a window, every row ever learned counts alike, so a
calibration that has drifted is corrected only as slowly as new rows
outweigh old ones.

1. **Give `window_rows`** to fit the last that many rows alone, or
   `window_size` for a span of the clock. A window also bounds the state.
2. **Or give `half_life`** to weigh each row by its decay. The state still
   holds every distinct score, so the rounding of step 2 above still
   bounds it.

This code lowers the true probability by 0.15 at every score halfway
through, and fits every row, the last 2,000 rows, and a half-life of 1,000
rows:

```python
# The same scores, rounded; the probability falls by 0.15 after row 10,000.
rng = np.random.default_rng(12)
p2 = np.where(np.arange(n) < n // 2, 0.2 + 0.6 * score ** 2, 0.05 + 0.6 * score ** 2)
clicked2 = (rng.uniform(0.0, 1.0, n) < p2).astype(float)
pl.DataFrame({"score": score.round(3), "clicked": clicked2, "p_true": p2}).write_parquet("drift.parquet")

# 1 and 2. Every row, a window of 2,000 rows, and a half-life of 1,000 rows.
specs = [
    rp.spec.isotonic("every_row", targets=["clicked"], features=["score"], out_of_bounds="clip"),
    rp.spec.isotonic("last_2000", targets=["clicked"], features=["score"], out_of_bounds="clip", window_rows=2_000),
    rp.spec.isotonic("hl_1000", targets=["clicked"], features=["score"], out_of_bounds="clip", half_life=1000),
]
o = pl.scan_parquet("drift.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# Each fit's mean error against the true probability, before the change and well after it.
for s in ("every_row", "last_2000", "hl_1000"):
    e = (o[s].struct.field("pred_clicked") - o["p_true"]).abs()
    print(f"{s}: rows 8,000 to 9,999 {e.filter(o['row'].is_between(8_000, 9_999)).mean():.4f}, rows from 15,000 {e.filter(o['row'] >= 15_000).mean():.4f}")
```

```text
every_row: rows 8,000 to 9,999 0.0132, rows from 15,000 0.0843
last_2000: rows 8,000 to 9,999 0.0281, rows from 15,000 0.0239
hl_1000: rows 8,000 to 9,999 0.0248, rows from 15,000 0.0215
```

Before the change, every row gives the closest fit. After it, the fit of
every row is still 0.08 off, where the window and the half-life have
followed the change. The cost of following is a noisier fit on a stable
stream, from fewer rows.

## Check the result

**Score the calibrated probability and the raw score side by side** with
`rp.eval.classification_metrics`. The expected calibration error, `ece`,
should fall, and the ROC AUC should barely move, since the calibration
keeps the order of the scores:

```python
# The first 2,000 rows of the first stream are the fit's start, so leave them out.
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
│ 0.4    ┆ 0.6    ┆ 4037 ┆ 0.477774  ┆ 0.464206    │
│ 0.6    ┆ 0.8    ┆ 3325 ┆ 0.672185  ┆ 0.66406     │
│ 0.8    ┆ 1.0    ┆ 571  ┆ 0.831233  ┆ 0.768827    │
└────────┴────────┴──────┴───────────┴─────────────┘
```

The ROC AUC falls a little because the fit is a step function: scores in
one step get one probability, and the order within it is lost.

| what you see | what it means | what to do |
|---|---|---|
| `pred_<t>` null, `not_identified`, on scores at the ends | the score lies beyond the range of the scores learned, under `out_of_bounds="nan"` | give `out_of_bounds="clip"` |
| an error that a group's state would pass `max_state_bytes` | the score has too many distinct values | round the score in the query, or give a window |
| `ece` low on the whole stream but high on its last rows | the calibration has drifted | give `window_rows`, `window_size` or `half_life` |
| a calibrated probability that falls as the score rises | the fit was given `increasing=False` | leave `increasing` at its default |
| a curve that should rise and then fall | a monotone fit cannot follow it | fit the curve with a spline basis, as [Fit a curve with splines](fit-a-curve-with-splines.md) shows |

Every parameter, among them `y_min`, `y_max` and `closed`, is in
`isotonic`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.isotonic),
and each field in [OUTPUTS.md](../OUTPUTS.md#isotonic).
