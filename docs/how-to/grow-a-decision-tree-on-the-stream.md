<!-- kind: how-to -->
# Grow a decision tree on the stream

This how-to is for anyone whose classes or target depend on the features
through thresholds and interactions, such as a class that turns on where
two features share a sign. It grows a Hoeffding tree one row at a time with
`hoeffding_tree_classifier` for a class and `hoeffding_tree_regressor` for
a number, and chooses how soon each leaf splits.

## Prerequisites

These steps need the library and a few numeric features:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- Numeric features, and a class column or a numeric target, one row an
  observation in [clock](../GLOSSARY.md#time) order.
- The parameters of
  [`rp.spec.hoeffding_tree_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_classifier)
  and
  [`rp.spec.hoeffding_tree_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_regressor),
  which their docstrings define. Their entries in MODELS.md, the
  [classification tree](../MODELS.md#hoeffding_tree_classifier--incremental-classification-tree)
  and the
  [regression tree](../MODELS.md#hoeffding_tree_regressor--incremental-regression-tree),
  give the split test.

## Classify with a tree

A leaf gathers statistics on each feature for at least `grace_period`
rows' weight. It then splits on the best feature and threshold once the
Hoeffding bound says the best split beats the next best at confidence
`1 - delta`. Each row is classed before it is learned.

1. **Name the class column in `label`, and every class in `classes`.** The
   `p_<class>` fields come in that order, and a class outside the list is
   refused, naming the row.
2. **Leave out `half_life`.** A tree has no decay: every row it has learned
   counts in its leaves' statistics, and `half_life` is refused.
3. **Give a larger `delta` than its default of 1e-7, such as 1e-3, for a
   tree that splits sooner.** A smaller `delta` asks for stronger evidence
   before each split. `grace_period`, 200 by default, sets how often a
   leaf tests for a split.
4. **Run the query, and read `class` and `p_<class>`.**

This code draws two features in −1 to 1, with class `"a"` where they share
a sign and `"b"` where they do not, and 10% of classes flipped. No straight
line separates the classes. It fits a linear classifier, `ew_class`, and
trees at two values of `delta`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 20,000 rows of a checkerboard: "a" where x0 and x1 share a sign, with 10% flipped.
rng = np.random.default_rng(31)
n = 20_000
x0 = rng.uniform(-1, 1, n)
x1 = rng.uniform(-1, 1, n)
flip = rng.random(n) < 0.1
cls = np.where((x0 * x1 > 0) ^ flip, "a", "b")
pl.DataFrame({"x0": x0, "x1": x1, "cls": cls}).write_parquet("quadrants.parquet")

# 1 to 3. A linear classifier, a tree at the default delta, and a tree at delta 1e-3.
specs = [
    rp.spec.ew_class("linear", features=["x0", "x1"], label="cls", classes=["a", "b"], half_life=float("inf"), precision_prior=1e-3, covariance_type="tied"),
    rp.spec.hoeffding_tree_classifier("tree", features=["x0", "x1"], label="cls", classes=["a", "b"]),
    rp.spec.hoeffding_tree_classifier("tree_soon", features=["x0", "x1"], label="cls", classes=["a", "b"], delta=1e-3),
]
out = pl.scan_parquet("quadrants.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# 4. The share of rows each one classed right, over three stretches of the stream.
for name in ("linear", "tree", "tree_soon"):
    shares = []
    for lo, hi in ((0, 1_999), (2_000, 4_999), (5_000, 19_999)):
        w = out.filter(pl.col("row").is_between(lo, hi))
        shares.append(f"{(w[name].struct.field('class').cast(pl.String) == w['cls']).mean():.3f}")
    print(f"{name}: rows 0-1,999 {shares[0]}, 2,000-4,999 {shares[1]}, 5,000 on {shares[2]}")
```

```text
linear: rows 0-1,999 0.530, 2,000-4,999 0.503, 5,000 on 0.454
tree: rows 0-1,999 0.517, 2,000-4,999 0.689, 5,000 on 0.847
tree_soon: rows 0-1,999 0.613, 2,000-4,999 0.846, 5,000 on 0.881
```

The best any model can do here is 0.9, since 10% of the classes are
flipped. The linear classifier does no better than a coin. The tree at
`delta=1e-3` reaches 0.85 by its 2,000th row, where the default waits
until after its 5,000th.

## Predict a number with a tree

`hoeffding_tree_regressor` fits one tree a target, each leaf predicting
the mean of its rows. A leaf summarizes each feature in buckets
`radius` wide, in the feature's own units, so the feature's scale decides
where a split can fall.

1. **Name the targets in `targets` and the features in `features`.**
2. **Put the features on a spread near 1, or set `radius` to about a
   tenth of their spread.** The default `radius` of 0.25 suits a feature of
   about unit spread. A feature on the scale of a return falls in two
   buckets and is split coarsely.

This code plants a target that steps up by 2 where a return passes 0.005,
and by 1 where a second feature passes 0.7. It fits the return as it is,
and divided by 0.02 to a spread of −1 to 1:

```python
# A target of two steps: +2 where ret > 0.005, +1 where vol > 0.7, and noise of 0.5.
rng = np.random.default_rng(32)
ret = rng.uniform(-0.02, 0.02, n)
vol = rng.uniform(0, 1, n)
truth = np.where(ret > 0.005, 2.0, 0.0) + np.where(vol > 0.7, 1.0, 0.0)
pl.DataFrame({"ret": ret, "vol": vol, "y": truth + rng.normal(0, 0.5, n), "truth": truth}).write_parquet("steps.parquet")

# 1 and 2. A linear fit, a tree on the raw return, and a tree on the return scaled to -1 to 1.
specs = [
    rp.spec.ewridge("linear", targets=["y"], features=["ret", "vol"], half_life=float("inf")),
    rp.spec.hoeffding_tree_regressor("tree_raw", targets=["y"], features=["ret", "vol"]),
    rp.spec.hoeffding_tree_regressor("tree_scaled", targets=["y"], features=["ret_scaled", "vol"]),
]
out = (
    pl.scan_parquet("steps.parquet")
    .with_columns(ret_scaled=pl.col("ret") / 0.02)
    .rheon.fit_predict(specs)
    .collect()
    .with_row_index("row")
)

# Each fit's error against the true steps on the second half.
late = out.filter(pl.col("row") >= 10_000)
for s in ("linear", "tree_raw", "tree_scaled"):
    print(f"{s}: {((late[s].struct.field('pred_y') - late['truth']) ** 2).mean() ** 0.5:.3f}")
```

```text
linear: 0.597
tree_raw: 0.639
tree_scaled: 0.186
```

On the raw return the tree cannot place the step at 0.005 and does worse
than a straight line. Scaled, it finds both steps.

## Check the result

**Measure the share classed right, or the error, over stretches of the
stream**, as the examples do. A tree that has stopped improving long
before the end has found what its splits can find.

| what you see | what it means | what to do |
|---|---|---|
| a tree no better than a constant for thousands of rows | the Hoeffding bound has not yet let a leaf split | give a larger `delta`, such as 1e-3, or a smaller `grace_period` |
| a regression tree no better than a straight line | a feature's spread is far from `radius`'s scale | scale the feature to a spread near 1, or set `radius` to a tenth of its spread |
| an error that `half_life` is refused | a tree learns without decay | leave `half_life` out |
| an error that `targets` is refused on the classifier | the classifier reads its class from `label` | name the class column in `label` and its values in `classes` |
| a tree whose accuracy stops rising early on a stream with many features | the tree may have reached `max_state_bytes`, where it stops growing and its weakest leaves stop splitting | give a larger `max_state_bytes`, or a `max_depth` |
| accuracy that falls after a change in the stream | a tree keeps every split it has made, and its leaves forget nothing | for a stream whose relation moves, use a model with a `half_life`, such as `ew_class` or `krls` |

Every parameter, among them `split_criterion`, `leaf_prediction` and
`max_depth`, is in each builder's docstring, and each field in OUTPUTS.md,
the [classification tree's](../OUTPUTS.md#hoeffding_tree_classifier) and
the [regression tree's](../OUTPUTS.md#hoeffding_tree_regressor).
