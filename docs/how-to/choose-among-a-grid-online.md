<!-- kind: how-to -->
# Choose among a grid's settings as the stream runs

Switch or blend across a spec's [grid points](../GLOSSARY.md#grids) online with `emit_selected=True` or `emit_averaged=True`, or select one fixed winner manually on an in-memory output frame with `rp.eval.metrics` matching `rp.eval.grid_search(..., n_splits=1)`.

## Prerequisites

Prepare the following before running online grid selection or a manual split:

- rheon installed with Polars, plus NumPy for the synthetic Parquet example.
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) with at least two [slots](../GLOSSARY.md#grids) per target — for `ewridge`, multiple `half_life` values, multiple `ridge` values, or multiple `feature_sets`. Specs with one slot per target refuse `emit_selected` and `emit_averaged` with an error listing the supported grid parameters.
- Familiarity with [Choose a model's settings from the stream's own errors](../CALIBRATION.md) for why selections must always be scored on unseen rows.

## Choose or average the grid's predictions

Both switches score every slot by exponentially weighted [out-of-sample](../explanation/out-of-sample.md) squared error, every slot at one memory, `selection_half_life` (default: the geometric mean of the grid's finite half-lives). One memory means the noise two slots share on a row cancels from their difference. `emit_selected` switches directly to whichever predicting slot has the lowest error so far. `emit_averaged` blends every predicting slot's prediction using weights driven by each slot's error ratio relative to the leader, controlled by `average_eta` (default: half the rows the score has counted). See [Choosing among a grid's settings](../DIAGNOSTICS.md#choosing-among-a-grids-settings) for the exact weight formula.

1. **Enable `emit_selected=True`, `emit_averaged=True`, or both in the spec.** `emit_selected` emits `selected_<t>` (the active slot name) and `pred_<t>__selected`. `emit_averaged` emits `pred_<t>__averaged`.
2. **Run the query.** Every selection and blend uses strictly prior rows, so both outputs are ready to serve immediately on every row.
3. **Evaluate all slots together with `rp.eval.metrics`.** Both `pred_<t>__selected` and `pred_<t>__averaged` appear as regular slots beside the underlying grid points.
4. **Check how often each slot won** by counting `selected_<t>`.

Fit five half-lives on a slowly wandering slope and compare each fixed half-life against online selection (`emit_selected`) and two averaging temperatures (the default and `average_eta=10`):

<details>
<summary>Generate synthetic input data (<code>wander.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate y = b * x0 + 0.5 * x1 + unit noise with b following a slow random walk.
rng = np.random.default_rng(9)
n = 40_000
x0, x1, e = rng.standard_normal((3, n))
b = 1.0 + np.cumsum(rng.normal(0, 0.01, n))
pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": b * x0 + 0.5 * x1 + e}).write_parquet("wander.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

wander = pl.scan_parquet("wander.parquet")

# 1. Fit five half-lives with online selection, default averaging, and a fixed eta of 10.
common = dict(
    targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0,
    half_life=[25.0, 100.0, 400.0, 1_600.0, 6_400.0],  # five half-lives fitted in one pass
)
halves = rp.spec.ewridge(
    "halves", **common,
    emit_selected=True,  # selected_y and pred_y__selected: lowest-error slot so far
    emit_averaged=True,  # pred_y__averaged: error-weighted blend across all five half-lives
)
sharp = rp.spec.ewridge("sharp", **common, emit_averaged=True, average_eta=10.0)  # a fixed temperature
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
pred_y__averaged         mse 1.0243, R² 0.9065
pred_y@h100              mse 1.0247, R² 0.9064
pred_y__selected         mse 1.0248, R² 0.9064
sharp: pred_y__averaged  mse 1.0291, R² 0.9060
pred_y@h400              mse 1.0403, R² 0.9050
pred_y@h25               mse 1.0522, R² 0.9039
pred_y@h1600             mse 1.1652, R² 0.8936
pred_y@h6400             mse 1.7094, R² 0.8439
selected @h100: 77% of the rows
selected @h400: 18% of the rows
selected @h1600: 4% of the rows
```

In hindsight, `half_life=100` wins among the fixed slots (`1.0247`), with `400` and `25` behind and `6,400` lagging badly (`1.7094`). Online selection picks `100` (`@h100`) on 77% of rows and `400` (`@h400`) on 18%, landing at `1.0248` MSE, level with the best fixed slot it could not know in advance. Every slot is scored at one memory, here the grid's geometric-mean half-life of 400 rows, so the noise the slots' errors share on a row cancels from their comparison. Scored at each slot's own half-life, the shortest is ranked on the fewest rows and wins streaks by noise. Default averaging (`1.0243`) beats both, because its temperature grows with the rows the score has counted; a fixed `average_eta=10` stays too soft once the score holds hundreds of rows (`1.0291`).

## Choose on one half, and report on the other

Use a manual split when you already hold a collected output frame in memory, or when you need a custom metric outside `rp.eval.grid_search`. While `rp.eval.grid_search` streams in bounded memory by keeping only a few sums per slot and fold, scoring manually with `rp.eval.metrics` holds the entire output frame in RAM.

1. **Collect the query output into memory** via `grid_out = wander.rheon.fit_predict([grid]).collect()`, storing one prediction per row and slot.
2. **Split the frame into matching halves** with `grid_out.head(grid_out.height - grid_out.height // 2)` and `grid_out.tail(grid_out.height // 2)`. Those are the exact selection and evaluation halves used by `rp.eval.grid_search(..., n_splits=1)`.
3. **Score each half with `rp.eval.metrics(half, grid)`**, producing one row per slot with its `mse`.
4. **Pick the slot with the lowest MSE on the first half.**
5. **Report that slot's MSE on the second half**, which played no part in choosing it.

Reusing `wander.parquet` and `common` above, run the manual split on the five-point half-life grid and verify exact agreement with `rp.eval.grid_search(..., n_splits=1)`:

```python
# 1. Execute the query on the shared wander.parquet stream and hold the output frame in memory.
grid = rp.spec.ewridge("grid", **common)
grid_out = wander.rheon.fit_predict([grid]).collect()
# 2 and 3. Split into first and second halves and score every slot on each half.
first = rp.eval.metrics(grid_out.head(grid_out.height - grid_out.height // 2), grid)
second = rp.eval.metrics(grid_out.tail(grid_out.height // 2), grid)
# 4. Select the lowest-MSE slot on the first half.
pick = first.sort("mse")["slot"][0]
# 5. Evaluate that chosen slot on the held-out second half.
print(f"by hand: {pick}, mse {second.filter(slot=pick)['mse'].item():.4f} on the second half")

# Verify identical slot and held-out MSE against streaming grid_search(n_splits=1).
table = rp.eval.grid_search(wander, grid, n_splits=1)
chosen = table.filter(pl.col("folds_chosen") == 1)["slot"].item()
print(f"grid_search: {chosen}, mse {table.filter(kind='choice')['mse'].item():.4f} on the second half")
```

```text
by hand: pred_y@h100, mse 1.0287 on the second half
grid_search: pred_y@h100, mse 1.0287 on the second half
```

## Decide between a choice as the stream runs and one fixed setting

Pick online switching versus fixed selection based on whether the best setting changes over time:

| goal | recommended approach |
|---|---|
| the best setting shifts during the stream | `emit_selected`, or `emit_averaged` to hedge smoothly among close slots |
| one fixed setting to deploy going forward | `rp.eval.grid_search`, which picks on earlier stretches and scores on held-out stretches ([Choose a model's settings from the stream's own errors](../CALIBRATION.md)) |
| manual selection on an output frame already in memory | `rp.eval.metrics` split across halves ([Choose on one half, and report on the other](#choose-on-one-half-and-report-on-the-other)) |

Never report the hindsight-best slot's MSE over the same rows used to pick it. Always score the selection on future rows ([Why the best error over a grid is optimistic](../explanation/grids-and-instances.md#why-the-best-error-over-a-grid-is-optimistic)).

## Key parameters

These options control online grid switching, averaging sharpness, and split selection:

| parameter | default | effect |
|---|---|---|
| `emit_selected` | `False` | emits `selected_<t>` and `pred_<t>__selected` from the lowest-error slot so far |
| `emit_averaged` | `False` | emits `pred_<t>__averaged`, an error-weighted blend across every slot |
| `selection_half_life` | geometric mean of the grid's finite half-lives | the one memory every slot's score is read at; `"own"` scores each slot at its own half-life |
| `average_eta` | half the rows the score has counted | sharpness of averaging weights; higher values concentrate weight on the leader (`inf` equals hard selection) |
| `n_splits` (`rp.eval.grid_search`) | `5` | number of forward time-series splits (`n_splits=1` matches a single half-and-half split) |

## Check that it worked

Compare `pred_<t>__selected` and `pred_<t>__averaged` against individual slots via `rp.eval.metrics`, and confirm that any manual split reproduces `rp.eval.grid_search(..., n_splits=1)` on the exact same winning slot and held-out MSE:

| what you see | what it means | what to do |
|---|---|---|
| `pred_<t>__selected` or `pred_<t>__averaged` sits near the best fixed slot | online selection tracks the winning slot cleanly | serve that combined slot |
| online selection trails several fixed slots while the best setting switches back and forth | `selection_half_life` remembers longer than each setting stays best | lower `selection_half_life`, or fix one setting via `rp.eval.grid_search` |
| `pred_<t>__averaged` trails `pred_<t>__selected` | a given `average_eta` is too low, leaving excess weight on weak slots | leave `average_eta` out so its default applies, or set a larger one (at `inf`, averaging reduces to hard selection) |
| `pred_<t>__averaged` is null on a row | no slot had both a prediction and a prior error yet (during warm-up) | evaluate rows after warm-up completes |
| manual split picks the same slot as `grid_search` with slightly different MSE | one slot warms up later: `rp.eval.metrics` scores each slot on its own non-null rows, while `grid_search` scores only rows where every slot is ready | filter `out` to rows where all slots are non-null before calling `rp.eval.metrics`, or use `rp.eval.grid_search` |
| manual split picks a different slot from `grid_search` | top slots nearly tie, or they were evaluated on slightly different warm-up rows | inspect both slots' errors and report the deployed slot's MSE on the held-out half |

When you want bounded-memory multi-split selection over large files without materializing an output frame in RAM, use `rp.eval.grid_search` directly ([Choose a model's settings from the stream's own errors](../CALIBRATION.md)).

## Next steps

Extend this workflow with these related guides:

- [Choose a model's settings from the stream's own errors](../CALIBRATION.md): bounded-memory multi-split selection with `rp.eval.grid_search`, `param_grid`, and look-ahead `gap=`.
- [Choose a ridge and half-life](choose-a-ridge-and-half-life.md): build practical 2D ridge and half-life grids for `ewridge`.
- [Grids, instances, and slots](../explanation/grids-and-instances.md): how grid points share state and why hindsight selection is optimistic.
- [Choosing among a grid's settings](../DIAGNOSTICS.md#choosing-among-a-grids-settings): exact error-ratio weight formula behind `emit_averaged`.
