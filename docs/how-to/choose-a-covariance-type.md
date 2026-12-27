<!-- kind: how-to -->
# Choose a covariance type

Configure `ew_class` to classify streaming rows accurately at minimal compute. Pick `covariance_type` (`"full"`, `"tied"`, or `"diag"`) under Gaussian classification (posterior predictive Student-t by default, or plug-in Gaussian via `reg_param` / `var_smoothing`), or switch `likelihood` to discrete naive Bayes for counts, indicators, or categories. Apply covariance shrinkage when rows are sparse relative to features, fix class priors for rare classes, add `window_size` when classes drift, and set `embargo` when a row's true class arrives late.

## Prerequisites

Prepare the environment, stream, and base `ew_class` parameters before comparing shapes:

- rheon installed with Polars, plus NumPy to generate the example streams.
- A clock-ordered Parquet file containing numeric [feature](../GLOSSARY.md#the-model-bank-and-what-it-reads) columns and a class column, scanned via `pl.scan_parquet`.
- An [`ew_class`](../models/clustering.md#ew_class--gaussian-classification-on-ew_cov-moments) spec specifying the class column in `label=`, all valid class names in `classes=`, and a positive `precision_prior` ridge for Gaussian classification (or `likelihood=` for count, binary, or categorical naive Bayes).

## Choose the shape of each class's covariance

Each class maintains a weight, mean vector, and covariance matrix, and incoming rows are assigned to the most likely class. `covariance_type` determines how much covariance structure the model estimates:

| `covariance_type` | when to choose it |
|---|---|
| `"full"` (default; quadratic discriminant analysis) | General default whenever classes may differ in feature variances or correlations |
| `"tied"` (linear discriminant analysis; one shared covariance) | Classes differ in location (means) while sharing a similar spread, reducing parameter count |
| `"diag"` (Gaussian naive Bayes; per-class variances only) | Throughput is the priority: at 20 features and three classes it runs 2.1× faster than `"tied"` and 4.8× faster than `"full"` ([Rows a second for each model](../PERFORMANCE.md#rows-a-second-for-each-model)), and the gap widens with feature count. Because `"diag"` ignores correlations, classes with identical marginals and opposite correlations look indistinguishable |

1. **Start with `"full"`** as the baseline that captures every class's feature correlations.
2. **Add `"tied"` and `"diag"` specs side by side in the same bank,** naming each spec after its shape.
3. **Compare each spec's `class` output against the `label=` column after [warm-up](../GLOSSARY.md#warm-up-and-readiness),** keeping the fastest shape that matches `"full"`'s accuracy.

This example compares all three shapes on two streams: `crossed` (identical marginals, opposite correlations `0.8` vs. `−0.8`) and `shifted` (shared covariance, separated means):

<details>
<summary>Generate synthetic input data (<code>crossed.parquet</code>, <code>shifted.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

rng = np.random.default_rng(8)
n = 6_000
label = rng.integers(0, 2, n)
z = rng.standard_normal((n, 2))
kind = np.array(["a", "b"])[label]
# Dataset 1: identical marginal distributions, opposite correlations (+0.8 vs. -0.8).
r = np.where(label == 0, 0.8, -0.8)
pl.DataFrame({"x": z[:, 0], "y": r * z[:, 0] + np.sqrt(1 - r**2) * z[:, 1], "kind": kind}).write_parquet("crossed.parquet")
# Dataset 2: shared covariance matrix, shifted class means.
xy = np.array([[0.0, 0.0], [1.5, 1.0]])[label] + z @ np.linalg.cholesky([[1.0, 0.6], [0.6, 1.0]]).T
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "kind": kind}).write_parquet("shifted.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1 and 2. Fit full, tied, and diag covariance shapes together in one bank.
shapes = [rp.spec.ew_class(shape, features=["x", "y"], label="kind", classes=["a", "b"],
                           covariance_type=shape, precision_prior=0.1, half_life=float("inf"))
          for shape in ("full", "tied", "diag")]
# 3. Measure post-warm-up accuracy across the last 5,000 rows of each stream.
for data in ("crossed", "shifted"):
    out = pl.scan_parquet(f"{data}.parquet").rheon.fit_predict(shapes).collect().tail(5_000)
    right = {shape: (out[shape].struct.field("class") == out["kind"]).mean() for shape in ("full", "tied", "diag")}
    print(f"{data}: " + ", ".join(f"{shape} {share:.3f}" for shape, share in right.items()))
```

```text
crossed: full 0.799, tied 0.466, diag 0.489
shifted: full 0.783, tied 0.783, diag 0.775
```

On `crossed`, `"tied"` and `"diag"` fall to coin-flip accuracy while `"full"` reaches `0.799`. On `shifted`, all three shapes achieve roughly `0.78`, making `"tied"` or `"diag"` the leaner choice.

## Shrink each class's covariance when the rows are few

**When a class's accumulated weight is small relative to the feature count, sample covariances become noisy and unshrunk `"full"` degrades below simpler shapes.** Setting `shrinkage` blends each class covariance `C` toward a target `(1 − s)·C + s·T`. `"ledoit_wolf"` and `"oas"` estimate `s` directly from each class's moments (or pass a float in `[0, 1]` to fix `s`).

By default (`shrinkage_target="diagonal"`), `T = diag(C)` and `s` is estimated on the correlation matrix. Each feature keeps its own variance while off-diagonal correlations shrink toward `0`, so rescaling any feature leaves the discriminant unchanged. When every feature shares one unit and you want eigenvalues shrunk together toward their mean variance `μ = tr(C)/p`, set `shrinkage_target="identity"` (`T = μ·I`). With a fixed float `shrinkage`, `shrinkage_target` also accepts a custom symmetric positive semidefinite `k × k` matrix.

1. **Set `shrinkage="oas"` or `shrinkage="ledoit_wolf"`** on `"full"` or `"tied"`. Under `"tied"`, rheon shrinks the pooled covariance once. `"oas"` implements Chen et al. (2010) Eq. 23, keeping the `2/p` terms omitted by scikit-learn's `OAS`. `"ledoit_wolf"` uses per-feature power-of-two scaling on its fourth cross-moments so it stays accurate across extreme feature scales (`1e-100` to `1e100`). `ew_class` refuses `shrinkage` under `"diag"` and refuses `"ledoit_wolf"` alongside `window_size`.
2. **Alternatively, pass `reg_param`** (matching scikit-learn's `QuadraticDiscriminantAnalysis(reg_param=...)`) to shrink toward the identity in raw feature units, or pass `var_smoothing` under `"diag"` (matching `GaussianNB`'s variance floor). `shrinkage`, `reg_param`, and `var_smoothing` are mutually exclusive.
3. **Keep `precision_prior`.** It is still added after shrinkage so a class observed only once stays invertible.

This example separates two classes by `0.25` in each of 30 features under a 200-row half-life (roughly 290 total rows of weight split across both classes):

```python
# Generate two classes separated by 0.25 along each of 30 features.
rng = np.random.default_rng(18)
n, k = 6_000, 30
label = rng.integers(0, 2, n)
names = [f"x{j}" for j in range(k)]
X = rng.standard_normal((n, k)) + np.outer(label, np.full(k, 0.25))
pl.DataFrame(X, schema=names).with_columns(kind=np.array(["a", "b"])[label]).write_parquet("wide.parquet")

# 1 and 2. Compare plain, OAS-shrunk, Ledoit-Wolf-shrunk, and reg_param full specs against tied and diag.
base = dict(features=names, label="kind", classes=["a", "b"], precision_prior=0.1, half_life=200.0)
specs = [
    rp.spec.ew_class("full", **base),
    rp.spec.ew_class("full_oas", shrinkage="oas", **base),
    rp.spec.ew_class("full_ledoit_wolf", shrinkage="ledoit_wolf", **base),
    rp.spec.ew_class("full_reg_param", reg_param=0.5, **base),
    rp.spec.ew_class("tied", covariance_type="tied", **base),
    rp.spec.ew_class("diag", covariance_type="diag", **base),
]
out = pl.scan_parquet("wide.parquet").rheon.fit_predict(specs).collect().tail(5_000)
for spec in specs:
    print(f"{spec['name']:>16}: {(out[spec['name']].struct.field('class') == out['kind']).mean():.3f} right")
```

```text
            full: 0.666 right
        full_oas: 0.741 right
full_ledoit_wolf: 0.740 right
  full_reg_param: 0.715 right
            tied: 0.738 right
            diag: 0.741 right
```

Plain `"full"` drops to `0.666`, whereas `"oas"` (`0.741`) and `"ledoit_wolf"` (`0.740`) recover full accuracy without assuming shared feature units. Every feature here shares unit variance, so `shrinkage_target="identity"` may shrink the sample variances together too, which gives `0.743` for both.

## Fix the class priors

**By default, `ew_class` weighs classes by their empirical stream frequencies.** Pass `priors` to enforce fixed weights instead (matching scikit-learn's `priors=`). Equal priors increase recall on a rare class while increasing false positives on that class.

1. **Pass `priors` as a list aligned with `classes` or a dict mapping each class to its probability,** summing to `1`.
2. **Evaluate the rare class separately** using recall (fraction of true rare rows found) and precision (fraction of predicted rare rows that are correct).

This example simulates a rare class `b` comprising 10% of rows and compares empirical frequencies against equal `[0.5, 0.5]` priors:

```python
# Generate an imbalanced stream where class b makes up 10% of rows.
rng = np.random.default_rng(19)
label = (rng.random(n) < 0.1).astype(int)
xy = rng.standard_normal((n, 2)) + np.outer(label, [1.5, 1.0])
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "kind": np.array(["a", "b"])[label]}).write_parquet("rare.parquet")

# 1. Compare default empirical class shares against fixed equal [0.5, 0.5] priors.
base = dict(features=["x", "y"], label="kind", classes=["a", "b"], precision_prior=0.1, half_life=float("inf"))
specs = [rp.spec.ew_class("empirical", **base), rp.spec.ew_class("equal", priors=[0.5, 0.5], **base)]
out = pl.scan_parquet("rare.parquet").rheon.fit_predict(specs).collect().tail(5_000)

# 2. Report overall accuracy alongside rare-class recall (found) and precision (named right).
for spec in specs:
    named, truth = out[spec["name"]].struct.field("class") == "b", out["kind"] == "b"
    print(f"{spec['name']:>9}: {(out[spec['name']].struct.field('class') == out['kind']).mean():.3f} right; "
          f"b found {(named & truth).sum() / truth.sum():.3f}, b named right {(named & truth).sum() / named.sum():.3f}")
```

```text
empirical: 0.913 right; b found 0.355, b named right 0.708
    equal: 0.821 right; b found 0.804, b named right 0.358
```

Equal priors more than double recall on class `b` (`0.804` vs. `0.355`) while cutting precision roughly in half (`0.358` vs. `0.708`). Balance `priors` according to the trade-off between missed detections and false alarms.

## Give `window_size` when the classes move

When class distributions swap or drift abruptly, an unbounded history blends old and new locations together and drives accuracy down. Adding a hard window drops stale class history past a cutoff.

1. **Set `window_size` in clock units** (or rows when no clock is set) so every class's moments reflect strictly the [hard window](forget-rows-past-a-window.md).
2. **Pass both specs to `rheon.fit_predict(specs)`.**
3. **Run the query with `collect()`.**
4. **Compare accuracy before, during, and after the shift.**

This example swaps the positions of classes `a` and `b` at row `3,000`, contrasting an unbounded spec against a 500-row hard window:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate two classes on opposite sides of x = 0 that swap places at row 3,000.
rng = np.random.default_rng(8)
n = 6_000
label = rng.integers(0, 2, n)
side = np.where(label == 0, -1.0, 1.0) * np.where(np.arange(n) < 3_000, 1.0, -1.0)
xy = np.column_stack([side, np.zeros(n)]) + rng.standard_normal((n, 2))
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "kind": np.array(["a", "b"])[label]}).write_parquet("swapped.parquet")

# 1. Compare full-history ew_class against a 500-row hard window.
common = dict(features=["x", "y"], label="kind", classes=["a", "b"], precision_prior=0.1, half_life=float("inf"))
specs = [rp.spec.ew_class("whole", **common), rp.spec.ew_class("window", **common, window_size=500.0)]
# 2 and 3. Stream swapped.parquet through both specs.
out = pl.scan_parquet("swapped.parquet").rheon.fit_predict(specs).collect()
# 4. Evaluate accuracy before the swap, during window turnover, and once the window clears.
for lo, hi in ((2_000, 3_000), (3_000, 3_500), (3_500, 6_000)):
    rows = out.slice(lo, hi - lo)
    right = {k: (rows[k].struct.field("class") == rows["kind"]).mean() for k in ("whole", "window")}
    print(f"rows {lo}-{hi - 1}: whole {right['whole']:.3f}, window {right['window']:.3f}")
```

```text
rows 2000-2999: whole 0.848, window 0.847
rows 3000-3499: whole 0.136, window 0.488
rows 3500-5999: whole 0.182, window 0.829
```

The unbounded spec stays anchored to the pre-swap means (`0.182`), whereas the 500-row hard window recovers to `0.829` as soon as pre-swap rows leave the window.

## Give `embargo` when the classes arrive late

When a row's true class becomes known only after a fixed delay, set `embargo` on `ew_class` just as on a regression spec ([Learn targets known late](learn-targets-known-late.md#give-every-row-the-same-delay)).

1. **Set `embargo=` in clock units** (such as `"5m"` on a timestamp clock, or a row count without a clock).
2. **Pass the spec to `rheon.fit_predict([late])`.**
3. **Run the query with `collect()`.** Every row is predicted on arrival, while its class is learned only after the embargo elapses, keeping `class` null until enough delayed rows mature.

Reusing `swapped.parquet` from [Give `window_size` when the classes move](#give-window_size-when-the-classes-move), this snippet holds every row's class for 50 rows before learning it:

```python
# 1. Delay learning each row's class by 50 rows.
late = rp.spec.ew_class("late", features=["x", "y"], label="kind", classes=["a", "b"],
                        precision_prior=0.1, half_life=float("inf"), embargo=50)
# 2 and 3. Stream the data and find the first row that receives a predicted class.
out = pl.scan_parquet("swapped.parquet").rheon.fit_predict([late]).collect().unnest("late").with_row_index("row")
print(f"first row with a class: {out.filter(pl.col('class').is_not_null())['row'][0]}")
```

```text
first row with a class: 52
```

Row 0's class is learned at row 50, and `class` remains withheld until `weight_sum` (counting learned rows with non-null `label`) meets `min_weight` two rows onward at row `52`.

## Key parameters

Configure class covariance structure, shrinkage, priors, and sliding memory with these core `ew_class` parameters:

| parameter | default | effect |
|---|---|---|
| `covariance_type` | `"full"` | Covariance shape per class: `"full"` (QDA), `"tied"` (shared LDA), or `"diag"` (Gaussian naive Bayes). |
| `precision_prior` | required unless `reg_param` or `var_smoothing` is set | Positive ridge added to each class covariance in squared feature units so single-row classes stay invertible. |
| `shrinkage`, `shrinkage_target` | `None`, `"diagonal"` | Covariance shrinkage (`"oas"`, `"ledoit_wolf"`, or a float in `[0, 1]`) for `"full"` or `"tied"`, toward `diag(C)` (`"diagonal"`, scale-free per feature), `μ I` (`"identity"`, same-unit eigenvalue shrinkage), or a custom `k × k` PSD matrix (fixed float only). |
| `reg_param` / `var_smoothing` | `None` | Mutually exclusive alternatives to `shrinkage`: identity regularization (`reg_param`) or diagonal variance floor (`var_smoothing`). |
| `priors` | `None` | Fixed class probabilities replacing empirical frequencies to trade precision for recall on rare classes. |
| `window_size` | `None` | Hard window span (clock units or rows) that drops stale class observations when class locations shift. |

## Check that it worked

Evaluate each spec's predicted `class` against the `label=` column after warm-up, and inspect per-class probabilities `p_<class>` to gauge confidence.

| what you see | what it means | what to do |
|---|---|---|
| `"tied"` or `"diag"` trails `"full"` sharply | classes differ in variance or feature correlation | keep `"full"` |
| `"full"` trails `"tied"` or `"diag"` | sample weight per class is small relative to feature count, causing noisy covariance inverses | add `shrinkage="oas"` or `shrinkage="ledoit_wolf"` |
| `class` drops near chance after a regime shift | class means moved and unbounded history averages old and new locations | set `window_size` (or shorten `half_life`) |
| `class` and `p_<class>` null on initial rows | learned weight (`weight_sum`) over rows with non-null `label` is below `min_weight`, or no class has arrived yet | evaluate rows after warm-up |
| `class` stays null past normal warm-up | `embargo` delays learning until the embargo window elapses | read rows past both embargo and warm-up |
| `ValueError` naming a row | the `label` column contains a value missing from `classes` | list every valid class name in `classes` |

For nonlinear decision boundaries without Gaussian class assumptions, switch to `hoeffding_tree_classifier` in [Grow a decision tree on the stream](grow-a-decision-tree-on-the-stream.md). When class labels are absent, switch to `gmm` in [Cluster rows with a Gaussian mixture](cluster-with-a-gaussian-mixture.md).

## Next steps

Extend this workflow with related guides and references:

- [`ew_class` in MODELS.md](../models/clustering.md#ew_class--gaussian-classification-on-ew_cov-moments) — posterior predictive Student-t and discrete naive Bayes equations, shrinkage details, and per-row complexity.
- [`ew_class` in OUTPUTS.md](../OUTPUTS.md#ew_class) — exact output field names, types, and null conditions.
- [Forget rows past a window](forget-rows-past-a-window.md) — configure hard windows and snapshot memory budgets.
- [Learn targets known late](learn-targets-known-late.md) — delay learning with `embargo` or `label_clock` when true labels arrive later.
