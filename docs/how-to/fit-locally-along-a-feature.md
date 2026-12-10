<!-- kind: how-to -->
# Fit locally along a feature

Fit a local linear model along a feature—such as tracking a curve in `x` that a single global straight line cannot follow—by sorting rows on that feature and using it as the spec's [clock](../GLOSSARY.md#time).

Any running-sums model such as `ewridge` becomes a one-sided local kernel regression when rows are sorted by a feature named in `clock=`. In that setup, the [half-life](../GLOSSARY.md#time) acts as a bandwidth measured directly in the feature's units ([A feature as the clock](../explanation/time-and-decay.md#a-feature-as-the-clock)). If your stream is too large to sort in memory, fit a smooth nonlinear curve in a single pass with [spline columns](fit-a-curve-with-splines.md) or [kernel ridge](fit-a-nonlinear-relation-with-kernel-ridge.md) instead.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for generating synthetic data and fitting the global linear baseline.
- A numeric feature column to sort and fit along. Because Polars must hold all rows in memory to sort them, the dataset must fit in RAM.

## Fit a model locally along a feature

Sort rows by the feature before the bank and pass that same column as `clock=`.

1. **Sort by the feature with `maintain_order=True`** before the bank, such as `pl.scan_parquet("curve.parquet").sort("x", maintain_order=True)`. Feature columns tie more often than timestamps, and `maintain_order=True` keeps tied rows deterministic so predictions stay reproducible.
2. **Pass the feature to `clock=`**, such as `clock="x"`.
3. **Set `half_life` to your desired bandwidth in the feature's units** (such as `half_life=0.25`) and set `gap_cap` to the widest gap that should decay (such as `gap_cap=1.0`). Each row weighs prior rows by `0.5 ** (Δx / half_life)`, capping any single distance `Δx` at `gap_cap`.
4. **Set `max_rows_between_solves=1` and `coef_every=0`** so the model solves at every row and records the local line through each row's neighborhood.
5. **Run the query** and read `pred_y` as the estimated curve at each row's `x`.

**Because the kernel is one-sided, predictions lag curvature.** Narrow `half_life` to reduce lag, or widen it to smooth noise. This example generates 1,200 noisy samples of `sin(x)` on `[−3, 3]` (noise standard deviation 0.1) and compares two local bandwidths against a global straight line using root-mean-square error against the true curve:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Generate 1,200 noisy points along sin(x) on [-3, 3] and save to Parquet.
rng = np.random.default_rng(1)
x = rng.uniform(-3.0, 3.0, 1200)
pl.DataFrame({"x": x, "y": np.sin(x) + 0.1 * rng.standard_normal(1200)}).write_parquet("curve.parquet")

# Fit a local linear regression along x using half_life as the feature-space bandwidth.
def local(bandwidth):
    kernel = rp.spec.ewridge(
        "kernel", targets=["y"], features=["x"],
        clock="x",                  # 2. treat feature x as the clock
        half_life=bandwidth,        # 3. kernel bandwidth in x's units
        gap_cap=1.0,                # cap decay across gaps wider than 1.0
        max_rows_between_solves=1,  # 4. solve at every row
        coef_every=0,               # emit local slope and intercept on every row
        min_weight=20.0,
    )
    query = pl.scan_parquet("curve.parquet").sort("x", maintain_order=True)   # 1. sort deterministically by x
    return query.rheon.fit_predict([kernel]).rheon.unnest([kernel]).collect()   # 5. collect local predictions

# Compare narrow (0.25) and wide (1.0) bandwidths against a global straight-line fit.
narrow, wide = local(0.25), local(1.0)
fit = narrow["pred_y"].is_not_null()                    # evaluate past warm-up rows
curve = narrow.filter(fit)
truth = np.sin(curve["x"].to_numpy())
line = np.polyval(np.polyfit(narrow["x"], narrow["y"], 1), curve["x"].to_numpy())

# Compute root-mean-square distance to true sin(x).
def rms(pred):
    return float(np.sqrt(np.mean((np.asarray(pred) - truth) ** 2)))

print(f"bandwidth 0.25: {rms(curve['pred_y']):.2f}")
print(f"bandwidth 1.0:  {rms(wide.filter(fit)['pred_y']):.2f}")
print(f"straight line:  {rms(line):.2f}")
```

```text
bandwidth 0.25: 0.08
bandwidth 1.0:  0.29
straight line:  0.39
```

## Key parameters

Control bandwidth, gap clamping, per-point solves, and warm-up stabilization with these core parameters on `ewridge`:

| parameter | default | effect |
|---|---|---|
| `clock` | `None` | Feature column sorted in ascending order whose distance `Δx` drives exponential kernel decay. |
| `half_life` | required | Kernel bandwidth in the sorted feature's units (`0.5 ** (Δx / half_life)`). |
| `gap_cap` | required with `clock` | Caps decay across wide sparse regions in the feature so isolated gaps do not erase local history. |
| `max_rows_between_solves` | `None` | Set `1` to solve the local linear fit at every feature value. |
| `coef_every` | `None` | Set `0` to record the local intercept and slope on every non-skipped row. |
| `min_weight` | `0` (or `k + 1` floor on solves) | Minimum local weight before emitting predictions; increase to withhold noisy left-edge estimates. |

## Check the result

**Compare the local fit's root-mean-square error against a global straight line.** In [Fit a model locally along a feature](#fit-a-model-locally-along-a-feature), the `0.25` bandwidth cuts RMS error to `0.08`, compared with `0.39` for a single straight line. Widening the bandwidth to `1.0` over-smooths the curvature (`0.29`), pulling the estimate most of the way back toward the global line.

| what you see | what it means | what to do |
|---|---|---|
| fitted curve lags sharp bends | one-sided kernel weights only smaller feature values | narrow `half_life` to track curvature faster |
| fitted curve looks jagged | bandwidth is too narrow for the observation density | widen `half_life` or increase `min_weight` |
| `ValueError` reporting a step back | rows were not sorted by the `clock` feature before the bank | call `.sort("x", maintain_order=True)` ahead of `.rheon.fit_predict` |
| tied feature values vary across runs | Polars `sort` reordered ties without `maintain_order=True` | pass `maintain_order=True` to `.sort(...)` |

When the dataset is too large to sort in memory or you need a two-sided curve without one-sided lag, switch to `rp.ops.natural_spline` in [Fit a curve with splines](fit-a-curve-with-splines.md) or `krls` in [Fit a nonlinear relation with kernel ridge](fit-a-nonlinear-relation-with-kernel-ridge.md).

## Fit other columns along the feature

**The `clock` column does not have to appear in `features`.** Put other columns in `features` to estimate how their regression slopes vary smoothly across `clock`.

1. **Place the other columns in `features` while keeping the sorting feature in `clock=`**, such as `features=["z"], clock="x"`, sorting the stream by `x` as in step 1 of [Fit a model locally along a feature](#fit-a-model-locally-along-a-feature).

## Next steps

Extend this workflow with related guides and references:

- [Fit a curve with splines](fit-a-curve-with-splines.md) — fit smooth curves in a single pass without sorting the stream.
- [Fit a nonlinear relation with kernel ridge](fit-a-nonlinear-relation-with-kernel-ridge.md) — model multi-feature nonlinearities with `krls`.
- [A feature as the clock](../explanation/time-and-decay.md#a-feature-as-the-clock) — how exponential decay behaves as a one-sided kernel in feature space.
- [Tutorial: Local fit with a clock](../tutorials/local-fit-with-a-clock.md) — end-to-end walkthrough of clock-ordered local fitting.
