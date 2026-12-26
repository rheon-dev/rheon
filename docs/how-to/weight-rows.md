<!-- kind: how-to -->
# Weight rows

Give some rows more influence than others in a fit, and understand how row weights affect `weight_sum`, `min_weight`, and clock steps.

A [weight](../GLOSSARY.md#the-model-bank-and-what-it-reads) sets how strongly a row counts when learned. In most models built on running sums, a row with weight 2 affects the fit identically to two rows with weight 1 at the same clock value; [Check how the model reads a weight](#check-how-the-model-reads-a-weight) lists the rest.

**Valid weights are exactly `0` or between `1e-100` and `1e100` in magnitude.** Negative weights in `[1e-100, 1e100]` are refused with an error. Nonzero weights below `1e-100` in magnitude (positive or negative) or above `1e100` count as missing, just like null, NaN, or ±inf. Rows with missing weights are skipped with null outputs and no clock step ([the range of numbers](../DATA-QUALITY.md#the-range-of-numbers)).

**Weight `0` makes a row prediction-only, whereas any valid positive weight keeps it part of the stream.** A zero-weight row receives a prediction, learns nothing, and does not advance the clock. The next row decays as if the zero-weight row were absent, and lags or seasons pass right over it ([Hold a row back](hold-a-row-back.md)). By contrast, a row with weight `1e-100` barely shifts the fit, yet still advances the clock, decays prior sums, and occupies a slot in lags and seasons. Watch out for computed weights that underflow: values below `1e-100` skip the row completely (no prediction), whereas values that underflow to exact `0` predict it without advancing the clock. To preserve a row's slot in lags without learning from it, set its target to null with Polars' `with_columns` instead.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The example uses `df` (400 rows where `y` is `1 + 2·x0 − x1` plus noise).
- A numeric weight column (non-negative, with values `0` or in `[1e-100, 1e100]`) present in the stream or created in the query with Polars' `with_columns`.

## Weight the rows

Pass the weight column name to `weight=` and align `min_weight` with the scale of your weights.

1. **Name the weight column in `weight=`**, such as `weight="w"`.
2. **Scale `min_weight` by the same factor as your weights on mean-form models.** Multiplying every weight by a constant leaves predictions unchanged and scales only `weight_sum` (and how soon `ewridge`'s `sigma` and `zscore` start, since their one-row-per-unknown floor is measured in weight). A `min_weight` tuned for unit weights withholds too few rows if weights average 10. For models where weight scale interacts with regularization or step size, see [Check how the model reads a weight](#check-how-the-model-reads-a-weight).
3. **Fit the stream** and inspect `weight_sum` to verify the accumulated weight backing each prediction.

This example sets row 100's weight to `0` and all other weights to `1`, then repeats with every weight multiplied by 10. Without decay, `weight_sum` equals the sum of prior row weights. It reads `df` from [Example data](../EXAMPLE-DATA.md):

```python
weighted = rp.spec.ewridge(
    "weighted", targets=["y"], features=["x0", "x1"], half_life=float("inf"),
    weight="w",                # 1. column holding per-row weights
)
# Build unit weights with row 100 zeroed out, then scale all weights by 10.
ones = df.with_columns(w=pl.when(pl.int_range(pl.len()) == 100).then(0.0).otherwise(1.0))
tens = ones.with_columns(pl.col("w") * 10)
fields = [rp.ModelBank([weighted]).fit_predict(frame)["weighted"].struct for frame in (ones, tens)]   # 3. fit both streams
# Inspect rows around row 100 and compare predictions and weight_sum after 10x scaling.
for row in [99, 100, 101, 102]:
    print(f"row {row}: pred_y {fields[0].field('pred_y')[row]:.4f}, weight_sum {fields[0].field('weight_sum')[row]:g}")
print(f"weights times 10: pred_y moves by at most {(fields[0].field('pred_y') - fields[1].field('pred_y')).abs().max():g}, "
      f"weight_sum is {fields[1].field('weight_sum')[-1] / fields[0].field('weight_sum')[-1]:g} times as large")
```

```text
row 99: pred_y -2.2004, weight_sum 99
row 100: pred_y 0.6661, weight_sum 100
row 101: pred_y 2.5369, weight_sum 100
row 102: pred_y 2.4487, weight_sum 101
weights times 10: pred_y moves by at most 0, weight_sum is 10 times as large
```

## Key parameters

Control per-row influence, readiness thresholds, and decay pace with these core weighting parameters:

| parameter | default | effect |
|---|---|---|
| `weight` | `None` | Numeric column holding per-row weights (`0` for predict-only, or `[1e-100, 1e100]` to learn). |
| `min_weight` | model default (e.g., `k + 1` on `ewridge`) | Accumulated weight required before outputs stop being null; scale proportionally with mean-form weights. |
| `half_life` | required on decaying specs | Exponential decay span combining multiplicatively with each positive row weight (zero-weight rows do not advance decay). |

## Check the result

**Check `weight_sum` around weighted rows and confirm scale invariance when expected.** In [Weight the rows](#weight-the-rows), row 100 receives a prediction while `weight_sum` stays at 100 on row 101 because row 100 carried weight `0`. Multiplying every weight by 10 changes `pred_y` by `0` and multiplies `weight_sum` by 10.

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` naming a row in the weight column | a weight was negative within `[1e-100, 1e100]` in magnitude | clip or filter negative weights in Polars before the bank |
| row skipped with null prediction instead of predict-only | a computed weight underflowed into `(0, 1e-100)` or exceeded `1e100`, counting as missing | clamp near-zero weights explicitly to `0.0` (predict-only) or clip into `[1e-100, 1e100]` |
| warm-up ends far earlier than expected | weights average above `1` while `min_weight` stayed at its unit-weight default | scale `min_weight` by your mean row weight on mean-form models |
| `ValueError` refusing `weight=` on the spec | `seqtest` and `audit` refuse row weights, and `rcov` allows only `0` or `1` | omit `weight`, or null the target column to skip learning a row |

To downweight volatile rows automatically from the target's robust scale instead of building static weights, switch to [Weight rows by a robust scale of the target](weight-rows-by-a-robust-scale.md). To exclude specific rows from learning while keeping their predictions, see [Hold a row back](hold-a-row-back.md).

## Check how the model reads a weight

**Most models read a row's weight as how much it counts against the others in their running sums.** Scaling all weights by a constant leaves the fit unchanged, and a row of weight 2 is two rows of weight 1 at its clock value. The models listed here interpret weights differently:

| model | how it reads a row's weight |
|---|---|
| `rls` | the sums read weight `k` as `k` copies, and `delta`, where one is given, counts rows of the learned rows' decayed mean weight, to which a row of weight `k` is one row: weights times a constant give the same fit, and every row at weight `k` is `k` copies of every row under `delta·k`; at uneven weights the two differ by the prior's share, which fades with it. `ewridge`'s default `ridge_scale="mean"` keeps both properties |
| `ewridge` under `ridge_scale="sum"` | as `rls`, with `ridge` in rows of each target's decayed mean weight: `k` copies of every row under `ridge·k` |
| `glm` | one observation per row, its weight how much it counts: information read at the weights over their own size and `ridge` in rows of their mean weight, so weights times a constant give the same fit; a row standing for many observations (trials, exposure) reads as one |
| `krls` | sample weight scaling the data term, `ridge` in rows of the rows' mean weight `m`, matching scikit-learn's `KernelRidge(alpha=ridge·m, sample_weight=...)` |
| `bandit` | per-arm sample weight against fixed `ridge`; `min_weight` checks only rows with a logged arm and reward |
| `kalman` | precision multiplier on observation noise: dividing `R_j` by `w` gives variance `obs_var / w` under fixed `obs_var=` |
| `sarima` | scales each row's share of the innovation variance in the likelihood |
| `sgd` | step-size multiplier: the gradient times the row's weight over the rows' decayed mean weight |
| `ftrl` | importance weight (as in Vowpal Wabbit), read over the rows' decayed mean weight |
| `pa` | step-size multiplier: the row's weight over the rows' decayed mean weight, capped at 1 |
| `hmm` | sum-scale count against the transition prior and, under `learn=True` with `"full"` or `"diag"` covariance, against the `prior_rows` covariance prior |
| `hoeffding_tree_classifier`, `hoeffding_tree_regressor` | frequency weight counted toward `grace_period` and leaf split statistics |
| `hawkes` | binary learn indicator: any positive weight learns the row's events at their marks, because event excitation is a property of the process |
| `rcov` | restricted to `0` or `1` because realized covariance sums raw returns; any other value is refused |
| `seqtest` | refused, because every learned row is a single betting trial; null the target to skip learning a row |
| `audit` | refused, because an audit counts raw column values regardless of weight |
| `corrchange` | reaches `weight_sum` and the `scalar` standardizer only; the correlation-change statistic treats rows unweighted |

## Next steps

Extend this workflow with related guides and references:

- [Hold a row back](hold-a-row-back.md) — use zero-weight rows or null targets to predict without learning.
- [Weight rows by a robust scale of the target](weight-rows-by-a-robust-scale.md) — compute adaptive inverse-variance weights online.
- [Decide when a model is ready](decide-when-a-model-is-ready.md) — pair `min_weight` with `min_settled_frac` and error-inflation gates.
- [The range of numbers](../DATA-QUALITY.md#the-range-of-numbers) — exact finite and underflow limits for weights, features, and clocks.
