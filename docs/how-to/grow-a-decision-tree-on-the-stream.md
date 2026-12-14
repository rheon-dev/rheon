<!-- kind: how-to -->
# Grow a decision tree on the stream

Fit nonlinear threshold rules and feature interactions online — such as quadrant patterns no straight line can separate — using `hoeffding_tree_classifier` for classes and `hoeffding_tree_regressor` for numeric targets.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for generating synthetic data and saving it to Parquet.
- Numeric features alongside either a class column or numeric target, ordered by [clock](../GLOSSARY.md#time).
- Reference documentation for [`rp.spec.hoeffding_tree_classifier`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_classifier) and [`rp.spec.hoeffding_tree_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_regressor), and split-test details in MODELS.md ([classification tree](../models/clustering.md#hoeffding_tree_classifier--incremental-classification-tree) and [regression tree](../models/forecasting-and-trees.md#hoeffding_tree_regressor--incremental-regression-tree)).

## Classify with a tree

Each leaf accumulates per-feature statistics for at least `grace_period` weight, then splits on the best feature and threshold once the Hoeffding bound confirms it beats the second-best split at confidence `1 - delta`. Every row is predicted before learning.

1. **Pass the class column in `label` and list all valid classes in `classes`.** Output fields `p_<class>` follow that exact order, and any row carrying an unlisted class is refused by row.
2. **Omit `half_life`.** Hoeffding trees accumulate counts without exponential decay and refuse `half_life`.
3. **Increase `delta` above its default `1e-7` (for example, `1e-3`) to split sooner.** Smaller `delta` demands stronger statistical separation before splitting, while `grace_period` (default `200`) sets how often each leaf evaluates potential splits.
4. **Run the query and read `class` and `p_<class>`.**

This example generates a two-feature checkerboard where class `"a"` holds whenever `x0` and `x1` sit on the same side of `0.25` (with 10% noise flips, giving a 0.9 ceiling). No linear boundary separates the four quadrants. It compares linear `ew_class` against trees at `delta=1e-7` and `delta=1e-3`:

<details>
<summary>Generate synthetic input data (<code>quadrants.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 20,000 checkerboard rows: class "a" when x0 and x1 sit on the same side of 0.25, with 10% class flips.
rng = np.random.default_rng(31)
n = 20_000
x0 = rng.uniform(-1, 1, n)
x1 = rng.uniform(-1, 1, n)
flip = rng.random(n) < 0.1
cls = np.where(((x0 > 0.25) == (x1 > 0.25)) ^ flip, "a", "b")
pl.DataFrame({"x0": x0, "x1": x1, "cls": cls}).write_parquet("quadrants.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1-3. Compare linear Gaussian classification against Hoeffding trees at two delta values.
specs = [
    rp.spec.ew_class("linear", features=["x0", "x1"], label="cls", classes=["a", "b"], half_life=float("inf"), precision_prior=1e-3, covariance_type="tied"),
    rp.spec.hoeffding_tree_classifier("tree", features=["x0", "x1"], label="cls", classes=["a", "b"]),
    rp.spec.hoeffding_tree_classifier("tree_soon", features=["x0", "x1"], label="cls", classes=["a", "b"], delta=1e-3),
]
out = pl.scan_parquet("quadrants.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# 4. Measure classification accuracy across three consecutive stretches of the stream.
for name in ("linear", "tree", "tree_soon"):
    shares = []
    for lo, hi in ((0, 1_999), (2_000, 4_999), (5_000, 19_999)):
        w = out.filter(pl.col("row").is_between(lo, hi))
        shares.append(f"{(w[name].struct.field('class').cast(pl.String) == w['cls']).mean():.3f}")
    print(f"{name}: rows 0-1,999 {shares[0]}, 2,000-4,999 {shares[1]}, 5,000 on {shares[2]}")
```

```text
linear: rows 0-1,999 0.574, 2,000-4,999 0.602, 5,000 on 0.610
tree: rows 0-1,999 0.634, 2,000-4,999 0.888, 5,000 on 0.896
tree_soon: rows 0-1,999 0.689, 2,000-4,999 0.894, 5,000 on 0.895
```

Because 10% of classes are flipped, `0.9` is the theoretical ceiling. `ew_class` plateaus near `0.61`, whereas `delta=1e-3` reaches `0.689` in the first 2,000 rows and `0.894` by rows 2,000–4,999. The default `delta` reaches `0.888` over rows 2,000–4,999 and `0.896` past row 5,000.

## Predict a number with a tree

`hoeffding_tree_regressor` grows one tree per target. Each leaf predicts its sample mean or a linear model of its rows, whichever has erred less on them. By default (`radius=None`), each leaf sizes every feature's quantization bucket width to `(8 / max_slots)` times that feature's local standard deviation, so features on very different scales split cleanly without manual rescaling.

1. **Pass the targets in `targets` and features in `features`.**
2. **Leave `radius=None` for mixed or unknown feature scales, or pass a positive `radius` to fix an absolute bucket width.** A fixed `radius=0.25` works for unit-scale features, but places an unscaled return around `±0.02` into only two buckets; the adaptive default isolates thresholds on both scales at once.

This example creates a step target jumping `+2` above `ret > 0.005` and `+1` above `vol > 0.7`. It compares linear ridge, the adaptive default on raw `ret` and `vol`, the same tree with `ret` rescaled to `[−1, 1]`, and a fixed `radius=0.25` override on raw `ret`:

```python
# Simulate a two-step target (+2 when ret > 0.005, +1 when vol > 0.7) with noise sd=0.5.
rng = np.random.default_rng(32)
ret = rng.uniform(-0.02, 0.02, n)
vol = rng.uniform(0, 1, n)
truth = np.where(ret > 0.005, 2.0, 0.0) + np.where(vol > 0.7, 1.0, 0.0)
pl.DataFrame({"ret": ret, "vol": vol, "y": truth + rng.normal(0, 0.5, n), "truth": truth}).write_parquet("steps.parquet")

# 1 & 2. Compare linear ridge, adaptive default on raw vs scaled ret, and fixed radius=0.25.
specs = [
    rp.spec.ewridge("linear", targets=["y"], features=["ret", "vol"], half_life=float("inf")),
    rp.spec.hoeffding_tree_regressor("tree_raw", targets=["y"], features=["ret", "vol"]),
    rp.spec.hoeffding_tree_regressor("tree_scaled", targets=["y"], features=["ret_scaled", "vol"]),
    rp.spec.hoeffding_tree_regressor("tree_fixed", targets=["y"], features=["ret", "vol"], radius=0.25),
]
out = (
    pl.scan_parquet("steps.parquet")
    .with_columns(ret_scaled=pl.col("ret") / 0.02)
    .rheon.fit_predict(specs)
    .collect()
    .with_row_index("row")
)

# Evaluate RMSE against the noiseless step surface on the second half.
late = out.filter(pl.col("row") >= 10_000)
for s in ("linear", "tree_raw", "tree_scaled", "tree_fixed"):
    print(f"{s}: {((late[s].struct.field('pred_y') - late['truth']) ** 2).mean() ** 0.5:.3f}")
```

```text
linear: 0.597
tree_raw: 0.110
tree_scaled: 0.137
tree_fixed: 0.450
```

With fixed `radius=0.25`, `tree_fixed` cannot isolate the `0.005` threshold and stays at `0.450`, its leaves' linear models standing in for the split it cannot make. The adaptive default (`tree_raw`) isolates both thresholds directly on the unscaled columns, cutting RMSE to `0.110` (comparable to `tree_scaled` at `0.137`).

## Key parameters

Control split confidence, evaluation cadence, numeric bucketing, and tree memory bounds with these parameters:

| parameter | default | effect |
|---|---|---|
| `delta` | `1e-7` | Hoeffding bound confidence level in `(0, 1)`; larger values (such as `1e-3`) split sooner with less evidence. |
| `grace_period` | `200.0` | Weight accumulated at a leaf between split evaluations; lowering it lets trees check for splits more often. |
| `tau` | `0.05` | Tie-breaking threshold splitting a leaf once the Hoeffding bound drops below `tau` even when two features are close. |
| `radius` (`hoeffding_tree_regressor`) | `None` | Quantization bucket width per feature: `None` adapts each feature to `(8 / max_slots) * sd_f`; a positive number fixes an absolute width in raw feature units. |
| `split_criterion` / `leaf_prediction` (`hoeffding_tree_classifier`) | `"info_gain"` / `"adaptive"` | Split score (`"info_gain"`, `"gini"`, `"hellinger"`) and leaf probability rule (`"adaptive"`, `"naive_bayes"`, `"majority"`). |
| `split_test` (`hoeffding_tree_classifier`) | `"class_means"` | Null-split test under `merit_preprune=True`: `"class_means"` (one-way ANOVA F-test across class means with Hoeffding fallback for spread-only splits) or `"hoeffding"` (Hoeffding bound alone). |
| `max_depth` / `max_state_bytes` | `None` / `262144` (256 KiB) | Caps tree depth and per-group state bytes; leaves past the memory cap deactivate lowest-merit branches. |

## Check the result

**Track accuracy or RMSE across sequential stretches of the stream**, as in [Classify with a tree](#classify-with-a-tree) and [Predict a number with a tree](#predict-a-number-with-a-tree). Once error plateaus, the tree has learned the splits supported by its features and memory budget. Grown tree leaves count toward both per-group `max_state_bytes` and bank-wide `ModelBank(max_total_bytes=...)`.

| what you see | what it means | what to do |
|---|---|---|
| tree predicts a constant for thousands of rows | Hoeffding bound has not triggered a split yet | increase `delta` (such as `1e-3`) or lower `grace_period` |
| regression tree with an explicit `radius` trails a linear model | fixed `radius` does not match the feature spread | leave `radius=None` so each feature adapts, or set `radius` near `(8 / max_slots) * sd` |
| error refusing `half_life` | Hoeffding trees learn without decay | omit `half_life` |
| error refusing `targets` on the classifier | classifier reads classes from `label` | pass `label` and `classes` instead of `targets` |
| accuracy plateaus early with many features | tree reached `max_state_bytes` and deactivated its weakest leaves | increase `max_state_bytes` or cap `max_depth` |
| accuracy drops after a concept shift | trees retain all historical splits and counts | switch to a decaying model such as `ew_class` or `krls` |

When the nonlinear relation drifts over time and must forget old regimes, switch to `krls` in [Fit a nonlinear relation with kernel ridge](fit-a-nonlinear-relation-with-kernel-ridge.md) or spline features on `ewridge` in [Fit a curve with splines](fit-a-curve-with-splines.md).

## Next steps

Extend this workflow with these related guides and references:

- [Fit a nonlinear relation with kernel ridge](fit-a-nonlinear-relation-with-kernel-ridge.md) — track smooth drifting nonlinearities with exponentially decaying `krls`.
- [Fit a curve with splines](fit-a-curve-with-splines.md) — pair causal `rp.ops.natural_spline` features with `ewridge` or `kalman`.
- [`hoeffding_tree_classifier` reference](../models/clustering.md#hoeffding_tree_classifier--incremental-classification-tree) and [output fields](../OUTPUTS.md#hoeffding_tree_classifier) — split criteria, Naive Bayes Adaptive leaves, and class probabilities.
- [`hoeffding_tree_regressor` reference](../models/forecasting-and-trees.md#hoeffding_tree_regressor--incremental-regression-tree) and [output fields](../OUTPUTS.md#hoeffding_tree_regressor) — bucketed regression splits and memory bounds.
