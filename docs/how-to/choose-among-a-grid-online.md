<!-- kind: how-to -->
# Choose among a grid's settings as the stream runs

When a spec fits a grid of settings — such as multiple half-lives, ridges, or feature subsets — turn on `emit_selected=True` or `emit_averaged=True` to emit one live combined prediction per row. Both adapt online as the best [grid point](../GLOSSARY.md#grids) shifts over the stream.

## Prerequisites

Prepare the following before enabling online grid selection:

- rheon installed with Polars, plus NumPy for the synthetic Parquet example.
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) with at least two [slots](../GLOSSARY.md#grids) per target — for `ewridge`, multiple `half_life` values, multiple `ridge` values, or multiple `feature_sets`. Specs with only one slot per target refuse `emit_selected` and `emit_averaged` with an error listing the supported grid parameters.

## Choose or average the grid's predictions

Both switches score every slot by exponentially weighted [out-of-sample](../explanation/out-of-sample.md) squared error. `emit_selected` switches directly to whichever slot has the lowest error so far. `emit_averaged` blends every slot's prediction using weights driven by each slot's error ratio relative to the leader, controlled by `average_eta` (default `1`). See [Choosing among a grid's settings](../DIAGNOSTICS.md#choosing-among-a-grids-settings) for the exact weight formula.

1. **Enable `emit_selected=True`, `emit_averaged=True`, or both in the spec.** `emit_selected` emits `selected_<t>` (the active slot name) and `pred_<t>__selected`. `emit_averaged` emits `pred_<t>__averaged`.
2. **Run the query.** Every selection and blend uses strictly prior rows, so both outputs are ready to serve immediately on every row.
3. **Evaluate all slots together with `rp.eval.metrics`.** Both `pred_<t>__selected` and `pred_<t>__averaged` appear as regular slots beside the underlying grid points.
4. **Check how often each slot won** by counting `selected_<t>`.

Fit five half-lives on a slowly wandering slope and compare each fixed half-life against online selection (`emit_selected`) and two averaging temperatures (`average_eta=1` and `10`):

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate y = b * x0 + 0.5 * x1 + unit noise with b following a slow random walk.
rng = np.random.default_rng(9)
n = 40_000
x0, x1, e = rng.standard_normal((3, n))
b = 1.0 + np.cumsum(rng.normal(0, 0.01, n))
pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": b * x0 + 0.5 * x1 + e}).write_parquet("wander.parquet")
wander = pl.scan_parquet("wander.parquet")

# 1. Fit five half-lives with online selection, default averaging (eta=1), and sharper averaging (eta=10).
common = dict(
    targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0,
    half_life=[25.0, 100.0, 400.0, 1_600.0, 6_400.0],  # five half-lives fitted in one pass
)
halves = rp.spec.ewridge(
    "halves", **common,
    emit_selected=True,  # selected_y and pred_y__selected: lowest-error slot so far
    emit_averaged=True,  # pred_y__averaged: error-weighted blend across all five half-lives
)
sharp = rp.spec.ewridge("sharp", **common, emit_averaged=True, average_eta=10.0)  # sharper weight on the leader
# 2. Stream the Parquet file through both specs.
out = wander.rheon.fit_predict([halves, sharp]).collect()

# 3. Rank every fixed slot, the online selection, and both averages by out-of-sample MSE.
scores = pl.concat([
    rp.eval.metrics(out, "halves"),
    rp.eval.metrics(out, "sharp").filter(slot="pred_y__averaged").with_columns(slot=pl.lit("sharp: pred_y__averaged")),
])
for slot, mse, r2 in scores.sort("mse").select("slot", "mse", "r2").iter_rows():
    print(f"{slot:24} mse {mse:.4f}, R² {r2:.4f}")
# 4. Count the top three most frequently selected half-lives.
held = out.select(pl.col("halves").struct.field("selected_y")).to_series().value_counts(normalize=True)
for slot, share in held.sort("proportion", descending=True).head(3).iter_rows():
    print(f"selected {slot}: {share:.0%} of the rows")
```

```text
pred_y@h100              mse 1.0249, R² 0.9064
sharp: pred_y__averaged  mse 1.0360, R² 0.9055
pred_y@h400              mse 1.0405, R² 0.9050
pred_y__selected         mse 1.0439, R² 0.9047
pred_y@h25               mse 1.0523, R² 0.9039
pred_y__averaged         mse 1.0570, R² 0.9035
pred_y@h1600             mse 1.1654, R² 0.8936
pred_y@h6400             mse 1.7095, R² 0.8439
selected @h25: 41% of the rows
selected @h400: 30% of the rows
selected @h100: 27% of the rows
```

In hindsight, `half_life=100` wins overall (`1.0249`), with `400` and `25` close behind and `6,400` lagging badly (`1.7095`). Online selection picks `25` (`@h25`) on 41% of rows, `400` (`@h400`) on 30%, and `100` (`@h100`) on 27%, landing at `1.0439` MSE. Because each half-life tracks its own error at its own decay rate, short half-lives average fewer rows and win streaks partly by noise. Default averaging (`average_eta=1`) still gives too much weight to poor long half-lives (`1.0570`), whereas `average_eta=10` concentrates weight on the leaders and beats hard selection (`1.0360`).

## Decide between a choice as the stream runs and one fixed setting

Pick online switching versus fixed selection based on whether the best setting changes over time:

| goal | recommended approach |
|---|---|
| the best setting shifts during the stream | `emit_selected`, or `emit_averaged` to hedge smoothly among close slots |
| one fixed setting to deploy going forward | `rp.eval.grid_search`, which picks on earlier stretches and scores on held-out stretches ([Choose a model's settings from the stream's own errors](../CALIBRATION.md)) |
| manual selection on an output frame already in memory | [Choose settings by hand](choose-settings-by-hand.md) |

Never report the hindsight-best slot's MSE over the same rows used to pick it. Always score the selection on future rows ([Why the best error over a grid is optimistic](../explanation/grids-and-instances.md#why-the-best-error-over-a-grid-is-optimistic)).

## Check that it worked

Compare `pred_<t>__selected` and `pred_<t>__averaged` against the individual slots using `rp.eval.metrics`:

| what you see | what it means | what to do |
|---|---|---|
| `pred_<t>__selected` or `pred_<t>__averaged` sits near the best fixed slot | online selection tracks the winning slot cleanly | serve that combined slot |
| online selection trails several fixed slots while the shortest half-life dominates `selected_<t>` | the shortest half-life averages too few rows and wins noisily | switch to `emit_averaged` with higher `average_eta`, drop the shortest half-life, or fix one setting via `rp.eval.grid_search` |
| `pred_<t>__averaged` trails `pred_<t>__selected` | `average_eta` is too low, leaving excess weight on weak slots | increase `average_eta` (at `inf`, averaging reduces to hard selection) |
| `pred_<t>__averaged` is null on a row | no slot had both a prediction and a prior error yet (during warm-up) | evaluate rows after warm-up completes |
