<!-- kind: how-to -->
# Scale a feature by its spread

Express regression coefficients per current standard deviation of each feature — instead of per raw unit — by computing streaming z-scores with `rp.ops.ewm_mean` and `rp.ops.ewm_std` before your model bank.

## Prerequisites

Make sure you have the library and a clocked stream ready:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The recipe reads `ticks.parquet` (`df`: 400 rows on unit-step clock `t`, where `y` is `1 + 2·x0 − x1` plus noise).
- A [clock](../GLOSSARY.md#time) column and its required [`gap_cap`](../GLOSSARY.md#time). Clock steps longer than `gap_cap` close open windows and cap model decay.

## Fit the model on z-scores

**Fit on streaming z-scores whenever the target tracks a feature relative to its current volatility.** A raw-feature slope stays in raw units across calm and volatile stretches alike, whereas a z-score slope measures the target's change per standard deviation of the feature at that point in the stream.

1. **Compute each feature's z-score with `rp.ops.ewm_mean` and `rp.ops.ewm_std` inside `.rheon.with_windows`** ([`rp.stream.with_windows`](https://rheon-dev.github.io/rheon/stream.html#rheon.polars.stream.with_windows)) before the [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads): `(x − rp.ops.ewm_mean(x, closed="left")) / rp.ops.ewm_std(x, closed="left")`. `closed="left"` compares each row with the rows before it, as a prediction is, so a row that is far out reads as far out. With the default `closed="right"` the row is in its own mean and spread, which caps its score. On one-second rows with a half-life of 30 minutes, a row 10 units from the mean of earlier rows whose spread is 1 reads 2.7 after a 299-second pause. Give both [window operators](../GLOSSARY.md#fitting-a-model) the same `half_life` in clock units ([Make features that look back over the stream](make-window-features.md)).
2. **Pass the z-score columns in `features`** using the same clock settings as `.rheon.with_windows`.
3. **Run the query.** Every fitted slope is now expressed per current standard deviation of its feature.

Because the true relationship in `ticks.parquet` ([Example data](../EXAMPLE-DATA.md)) is `y` = `1 + 2·x0 − x1`, the true per-standard-deviation slope on `z_x0` is `2 × sd_x0` (and `−1 × sd_x1` on `z_x1`). This recipe verifies `rp.ops.ewm_std` against Polars' `ewm_std` and compares the fitted slopes against truth:

```python
# Compute streaming z-scores and spreads, then fit a ridge regression on the z-scores.
row_clock = dict(clock="t", gap_cap=10.0)                # shared clock (t steps by 1 per row)
spread = dict(half_life=100.0)                           # decay half-life for both mean and spread
before = dict(spread, closed="left")                     # read the rows before this one, as a prediction does
zscored = pl.scan_parquet("ticks.parquet").rheon.with_windows(
    z_x0=(pl.col("x0") - rp.ops.ewm_mean("x0", **before)) / rp.ops.ewm_std("x0", **before),   # x0 z-score
    z_x1=(pl.col("x1") - rp.ops.ewm_mean("x1", **before)) / rp.ops.ewm_std("x1", **before),
    sd_x0=rp.ops.ewm_std("x0", **spread), sd_x1=rp.ops.ewm_std("x1", **spread),
    **row_clock,
)
per_sd = rp.spec.ewridge("per_sd", targets=["y"], features=["z_x0", "z_x1"], half_life=100.0, **row_clock)
fitted = zscored.rheon.fit_predict([per_sd]).collect()   # execute lazy query

# Verify rp.ops.ewm_std against Polars' ewm_std and compare final slopes to truth.
polars_sd = pl.read_parquet("ticks.parquet")["x0"].ewm_std(half_life=100.0, adjust=False)
print(f"rp.ops.ewm_std against Polars' ewm_std: largest difference {(fitted['sd_x0'] - polars_sd).abs().max():.12f}")
last = fitted.row(-1, named=True)
intercept, b0, b1 = last["per_sd"]["coef"]
print(f"per standard deviation: z_x0 {b0:.2f} (truth 2 x {last['sd_x0']:.2f} = {2 * last['sd_x0']:.2f}), "
      f"z_x1 {b1:.2f} (truth -1 x {last['sd_x1']:.2f} = {-last['sd_x1']:.2f})")
```

```text
rp.ops.ewm_std against Polars' ewm_std: largest difference 0.000000000000
per standard deviation: z_x0 1.76 (truth 2 x 0.95 = 1.90), z_x1 -0.90 (truth -1 x 0.98 = -0.98)
```

## Key parameters

Control decay memory, window boundaries, spread estimation, and downstream standardization across `.rheon.with_windows` and the spec with these five parameters:

| parameter | default | effect |
|---|---|---|
| `half_life` (`ewm_mean`, `ewm_std`) | required | Decay half-life in clock units (or rows without a clock) shared by the running mean and spread. |
| `clock`, `gap_cap` (`with_windows`) | `None` | Clock column and gap cap matching the downstream spec; gaps beyond `gap_cap` close open windows. |
| `window_size`, `closed` (`ewm_mean`, `ewm_std`) | `None`, `"right"` | Optional hard trailing window cutoff and boundary rule (`"right"`, `"left"`, `"both"`, or `"none"`). |
| `min_samples`, `bias` (`ewm_std`) | `1`, `False` | Minimum rows before emitting a spread and unbiased (`False`) vs. population (`True`) variance scaling. |
| `standardize` (downstream spec) | model default | Set `standardize=False` on `kalman` or `ftrl` when passing precomputed z-scores so features are not scaled twice. |

## Check the result

**Multiply each true raw slope by the feature's current spread to verify the z-score coefficients.** On the final row, both fitted slopes sit within `0.1` of `2 × sd_x0` (`1.90`) and `−1 × sd_x1` (`−0.98`).

**Verify `rp.ops.ewm_std` against Polars' `ewm_std(..., adjust=False)`.** On a unit-step clock with `half_life` in rows, both agree to `0.000000000000` — with rheon running in bounded memory in one streaming pass instead of materializing the column. On uneven clocks, `rp.ops.ewm_mean` and `rp.ops.ewm_std` weight each observation by its held time interval ([WINDOWS.md](../WINDOWS.md)).

| what you see | what it means | what to do |
|---|---|---|
| opening rows emit null z-scores | `rp.ops.ewm_std` needs at least two observations to produce a non-zero spread | allow warm-up rows to pass, or gate predictions with `min_weight` |
| `rp.ops.ewm_std` differs from Polars' `ewm_std` | clock spacing is uneven, or Polars defaulted to `adjust=True` | pass `adjust=False` on unit-step clocks, or review time weighting in [WINDOWS.md](../WINDOWS.md) |
| `kalman` or `ftrl` slopes behave unexpectedly on z-scores | the model standardized pre-scaled features a second time | set `standardize=False` on `kalman` or `ftrl` when passing z-score columns |
| extreme z-scores on flat stretches | feature spread approached `0`, dividing by a tiny standard deviation | floor the spread or skip constant features in Polars before dividing |

When you want raw-unit slopes with a scale-invariant ridge penalty rather than volatility-normalized slopes, pass `standardize=True` directly on `ewridge` ([Choose a ridge and a half-life](choose-a-ridge-and-half-life.md)). For outlier-resistant scaling based on running robust spread, see [Weight rows by a robust scale](weight-rows-by-a-robust-scale.md).

## Use z-scores with any model

**Precomputed z-score columns work identically across every model family.** Inside `.rheon.with_windows`, `ewm_mean` and `ewm_std` share one pass over the window, adding one column per scaled feature that `ewridge`, `rls`, `kalman`, and every other spec read like any regular input.

- **`kalman`:** Pass `standardize=False` alongside pre-scaled z-score columns so the filter does not standardize them a second time.
- **`ftrl`:** Feed centered z-score columns near `0` with `standardize=False` (or pass raw features with `standardize=True`), because unstandardized `ftrl` does not center features. See [`rheon.spec.ftrl`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ftrl) (*Features at a level* and *Standardizing*) for how `standardize` interacts with `l1` sparsity.

**On minute returns, every model lost less with z-scored features.** [Features as z-scores](../VALIDATION.md#6-features-as-z-scores-the-per-standard-deviation-recipe) evaluates four specs (`ewridge` at two solve schedules, `rls`, and `kalman`) on BTCUSDT 1-minute and 5-minute log returns at a 500-minute half-life. Although every out-of-sample R² stays below `0` on noisy minute returns, z-scoring moves every model closer to `0` on both horizons:

| model | next minute, raw | next minute, z-scores | next five minutes, raw | next five minutes, z-scores |
|---|---|---|---|---|
| `ewridge`, at its default solve cadence | -0.0148 | -0.0111 | -0.0521 | -0.0390 |
| `ewridge`, solved every row | -0.0647 | -0.0503 | -0.1113 | -0.0531 |
| `rls` | -0.0644 | -0.0503 | -0.1108 | -0.0531 |
| `kalman` | -0.0647 | -0.0504 | -0.1113 | -0.0536 |

## Next steps

Extend this workflow with related guides and references:

- [Make features that look back over the stream](make-window-features.md) — compute hard-window and exponentially weighted features lazily with `.rheon.with_windows`.
- [Weight rows by a robust scale](weight-rows-by-a-robust-scale.md) — downweight volatile stretches using running robust spread estimates.
- [Choose a ridge and a half-life](choose-a-ridge-and-half-life.md) — compare raw features against `ewridge(..., standardize=True)`.
- [Streaming windows reference](../WINDOWS.md) — clock-time weighting, `closed` boundaries, and checkpointing for `rp.ops.*`.
