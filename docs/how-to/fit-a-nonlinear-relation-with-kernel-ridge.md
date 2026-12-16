<!-- kind: how-to -->
# Fit a nonlinear relation with kernel ridge

Capture smooth curves and feature interactions without hand-crafting spline knots by fitting `krls` (online kernel ridge regression), tuning its kernel length scale `gamma`, and keeping the fit current under drift.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for generating synthetic data and saving it to Parquet.
- One or more targets and a handful of numeric features ordered by [clock](../GLOSSARY.md#time). When `gamma` is omitted on a non-linear kernel, `krls` learns robust per-feature scales automatically; if you pass an explicit `gamma`, standardize features with different scales before passing them to `krls`.
- Reference documentation for [`rp.spec.krls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.krls) and its equations in [MODELS.md](../models/forecasting-and-trees.md#krls--online-kernel-regression).

## Fit the relation and choose the length scale

By default, `krls` maintains a compact dictionary of up to `max_atoms` representative rows chosen by approximate linear dependence (ALD), solving kernel ridge regression over that dictionary before learning each incoming row.

1. **Pass the targets in `targets` and features in `features`.**
2. **Start with `kernel="rbf"`** (the Gaussian kernel $`\exp(-\gamma \lVert x - y \rVert^2)`$) unless your problem specifically calls for `"laplacian"`, `"poly"`, or `"linear"`.
3. **Leave `gamma=None` for automatic per-feature scaling, or set an explicit `gamma` near $1 / (k \cdot \text{Var}(x))$ in raw units.** With `gamma=None`, `krls` freezes robust per-feature scales once scale uncertainty drops below `scale_precision` (`0.25` by default) and applies `1 / len(features)` on standardized coordinates. A `gamma` far too small treats every row as identical and collapses toward the mean, whereas a `gamma` far too large isolates every row, fills the dictionary immediately, and overfits noise.
4. **Keep `max_atoms=100` unless diagnostics show the dictionary saturating.** Pass `emit_n_atoms=True` and monitor `n_atoms`. If `n_atoms` hits `max_atoms` while accuracy still improves, increase `max_atoms`. Each atom adds state memory, and specs exceeding `max_state_bytes` (256 KB by default) are refused at construction with the largest `max_atoms` that fits. Bank-wide `ModelBank(max_total_bytes=...)` counts grown atoms across groups.
5. **Tune `ridge`** (scikit-learn's `alpha`, default `1.0`), increasing it on noisier targets.

This example simulates the nonlinear surface $\sin(2 x_0) + 0.5 x_1^2$ over two features of variance $4/3$, comparing linear ridge against `krls` at default settings (`gamma=None`), too few atoms (`max_atoms=20`), and an oversized `gamma=50.0`:

<details>
<summary>Generate synthetic input data (<code>surface.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 10,000 rows from sin(2*x0) + 0.5*x1^2 with noise sd=0.2.
rng = np.random.default_rng(21)
n = 10_000
x0 = rng.uniform(-2, 2, n)
x1 = rng.uniform(-2, 2, n)
truth = np.sin(2 * x0) + 0.5 * x1 ** 2
pl.DataFrame({"x0": x0, "x1": x1, "y": truth + rng.normal(0, 0.2, n), "truth": truth}).write_parquet("surface.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1-4. Compare linear ridge against default krls, few atoms, and overly large gamma.
specs = [
    rp.spec.ewridge("linear", targets=["y"], features=["x0", "x1"], half_life=float("inf")),
    rp.spec.krls("kernel", targets=["y"], features=["x0", "x1"], emit_n_atoms=True),
    rp.spec.krls("few_atoms", targets=["y"], features=["x0", "x1"], max_atoms=20, emit_n_atoms=True),
    rp.spec.krls("gamma_50", targets=["y"], features=["x0", "x1"], gamma=50.0, emit_n_atoms=True),
]
out = pl.scan_parquet("surface.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# Evaluate RMSE against the noiseless surface on the second half and report peak atoms used.
late = out.filter(pl.col("row") >= 5_000)
for s in ("linear", "kernel", "few_atoms", "gamma_50"):
    rmse = ((late[s].struct.field("pred_y") - late["truth"]) ** 2).mean() ** 0.5
    atoms = late[s].struct.field("n_atoms").max() if s != "linear" else "-"
    print(f"{s}: error {rmse:.3f}, atoms {atoms}")
```

```text
linear: error 0.861, atoms -
kernel: error 0.049, atoms 33
few_atoms: error 0.064, atoms 20
gamma_50: error 0.672, atoms 100
```

Default `krls` tracks the surface to ~0.05 (`0.049`) using only 33 of its 100 atoms, whereas linear ridge misses by ~0.86 (`0.861`). Capping `max_atoms=20` increases error to `0.064`, while `gamma=50` fills all 100 atoms early and fails to generalize (`0.672`).

## Keep the fit current when the relation moves

Without decay or a window, every past observation carries equal weight, so a shifting nonlinear relation adapts slowly as new rows dilute old ones.

1. **Add `half_life` to decay past observations** while keeping the ALD dictionary intact. Memory stays bounded strictly by `max_atoms`, making exponential decay the faster, lower-memory choice.
2. **Or set `window_rows` or `window_size` for exact sliding-window kernel ridge**, matching scikit-learn's `KernelRidge` over the active window. Because exact window factors grow quadratically with window rows, the default `max_state_bytes` holds up to 249 rows for two features. Sliding-window mode refuses finite `half_life`, `max_atoms`, and `ald_threshold`.

This example flips the sign of `sin(2 x0)` at row 5,000, comparing undecayed `krls`, `half_life=500`, and `window_rows=240`:

```python
# Flip the sign of sin(2*x0) halfway through the 10,000-row stream.
rng = np.random.default_rng(22)
truth2 = np.where(np.arange(n) < n // 2, np.sin(2 * x0), -np.sin(2 * x0)) + 0.5 * x1 ** 2
pl.DataFrame({"x0": x0, "x1": x1, "y": truth2 + rng.normal(0, 0.2, n), "truth": truth2}).write_parquet("flip.parquet")

# 1 & 2. Compare undecayed krls, exponential decay (half_life=500), and a 240-row exact window.
specs = [
    rp.spec.krls("every_row", targets=["y"], features=["x0", "x1"]),
    rp.spec.krls("half_life", targets=["y"], features=["x0", "x1"], half_life=500),
    rp.spec.krls("window", targets=["y"], features=["x0", "x1"], window_rows=240),
]
o = pl.scan_parquet("flip.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# Compare RMSE before the flip (rows 4,000..4,999) and after adaptation (rows 7,000+).
for s in ("every_row", "half_life", "window"):
    e = o[s].struct.field("pred_y") - o["truth"]
    before = (e.filter(o["row"].is_between(4_000, 4_999)) ** 2).mean() ** 0.5
    after = (e.filter(o["row"] >= 7_000) ** 2).mean() ** 0.5
    print(f"{s}: rows 4,000 to 4,999 {before:.3f}, rows from 7,000 {after:.3f}")
```

```text
every_row: rows 4,000 to 4,999 0.062, rows from 7,000 0.785
half_life: rows 4,000 to 4,999 0.156, rows from 7,000 0.156
window: rows 4,000 to 4,999 0.286, rows from 7,000 0.276
```

The undecayed model still blends pre- and post-flip surfaces 2,000 rows after the break (`0.785`). Both `half_life=500` (`0.156`) and `window_rows=240` (`0.276`) adapt cleanly, with the smaller window showing slightly higher variance from fewer active rows.

## Key parameters

Control the kernel family, length scale, dictionary budget, and forgetting mode with these `krls` parameters:

| parameter | default | effect |
|---|---|---|
| `kernel` | `"rbf"` | Similarity function: `"rbf"` (Gaussian), `"laplacian"`, `"poly"` (with `degree=3`, `coef0=1.0`), or `"linear"`. |
| `gamma` | `None` (standardized `1 / len(features)`) | Inverse length scale for `"rbf"`, `"laplacian"`, and `"poly"`. When omitted, `krls` learns robust per-feature scales until uncertainty in `ln s_j` falls below `scale_precision` (`0.25` by default) and applies `1 / len(features)` to standardized features (centered for `"poly"`); pass a positive float to pin an explicit scale without scale warm-up. |
| `scale_drift_factor` | `4.0` (when `gamma=None`) | Post-freeze variance-ratio threshold above which a one-time `ReadinessWarning` is emitted; set `float("inf")` to disable the warning. Refused beside explicit `gamma` or `kernel="linear"`. |
| `ridge` | `1.0` | L2 regularization penalty (scikit-learn's `alpha`); increase it on noisier targets. |
| `max_atoms` | `100` | Maximum ALD dictionary size (refused in sliding-window mode); checked against `max_state_bytes` (`256 KiB` default). |
| `ald_threshold` | `1e-3` | Relative projection-residual cutoff in `[0, 1)` deciding when a row joins the dictionary (refused in sliding-window mode). |
| `half_life` / `window_rows` / `window_size` | `None` (undecayed) | Exponential decay over ALD atoms (`half_life`) or exact sliding-window kernel ridge (`window_rows` / `window_size`, mutually exclusive with finite `half_life` and `max_atoms`). |
| `emit_n_atoms` | `False` | Add `n_atoms` per row so you can check whether the dictionary stays collapsed at `1` or saturates `max_atoms`. |

## Check the result

**Compare `resid_<t>` against a linear baseline on the same rows**, then check `n_atoms` against `max_atoms` to confirm the dictionary is neither collapsed nor saturated.

| what you see | what it means | what to do |
|---|---|---|
| predictions near the mean with `n_atoms` stuck at 1 | explicit `gamma` is far too small for feature scales | omit `gamma` for automatic per-feature scaling, increase `gamma`, or standardize features to unit variance |
| `n_atoms` hits `max_atoms` immediately with poor fit | `gamma` is far too large | reduce `gamma` toward `1 / (features × variance)` |
| `n_atoms` hits `max_atoms` while accuracy keeps improving | dictionary too small to cover feature space | increase `max_atoms` (and `max_state_bytes` if refused) |
| error saying group state exceeds `max_state_bytes` | `max_atoms` or `window_rows` exceeds state cap | use the maximum size named in the error or increase `max_state_bytes` |
| fit fails to adapt after a relationship shift | undecayed fit weights all history equally | add `half_life` or switch to `window_rows` / `window_size` |
| error refusing `coef_every` or `emit_se_coef` | `krls` has no per-feature linear coefficients | read predictions, or use splines in a linear model when coefficients are required |

When nonlinearity lies along known features and you need explicit linear coefficients, switch to [Fit a curve with splines](fit-a-curve-with-splines.md). For sharp thresholds and axis-aligned splits, use `hoeffding_tree_regressor` in [Grow a decision tree on the stream](grow-a-decision-tree-on-the-stream.md).

## Next steps

Extend this workflow with these related guides and references:

- [Fit a curve with splines](fit-a-curve-with-splines.md) — fit smooth additive curves with explicit linear slopes via `rp.ops.natural_spline` and `ewridge`.
- [Grow a decision tree on the stream](grow-a-decision-tree-on-the-stream.md) — model non-smooth interactions and step changes with `hoeffding_tree_regressor`.
- [`krls` reference](../models/forecasting-and-trees.md#krls--online-kernel-regression) — ALD update equations, exact window parity, and state footprint rules.
- [Output fields for `krls`](../OUTPUTS.md#krls) and [`rheon.spec.krls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.krls) — full parameter reference and `n_atoms` output schema.
