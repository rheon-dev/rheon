<!-- kind: explanation -->
# Grids, instances and slots

Passing lists of settings to a single spec lets rheon evaluate many configurations side by side in one streaming pass. This guide explains how specs share work across instances and grid points, how output slots map to those configurations, and why selecting the lowest error across a grid looks overly optimistic.

**A single spec with list-valued parameters fits every combination together in one pass.** Each [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) inside a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) expands list parameters into a [grid](../GLOSSARY.md#grids) of [grid points](../GLOSSARY.md#grids) — for example, `half_life=100`, `ridge=0.1`, and feature set `one`. Work is shared according to what each parameter changes:

```text
  Spec ("m")
   ├── Instance @h100  (owns 1 Gram)
   │    ├── solve: one  × ridge=1e-6  ──► slot pred_y__one_r0.000001@h100
   │    ├── solve: one  × ridge=0.1   ──► slot pred_y__one_r0.1@h100
   │    ├── solve: both × ridge=1e-6  ──► slot pred_y__both_r0.000001@h100
   │    └── solve: both × ridge=0.1   ──► slot pred_y__both_r0.1@h100
   ├── Instance @h1000 (owns 1 Gram)
   │    └── ... 4 more solves         ──► 4 more pred_y__* slots
   └── Online combiners (across all 8 points)
        ├── emit_selected=True        ──► slot pred_y__selected
        └── emit_averaged=True        ──► slot pred_y__averaged
```

Because each [half-life](../GLOSSARY.md#time) changes how fast past rows fade, every half-life keeps its own [state](../GLOSSARY.md#saving-and-serving) inside an [instance](../GLOSSARY.md#grids) (an internal model state for that half-life, not a separate Python object). In `ewridge`, that state is one [Gram](../GLOSSARY.md#fitting-a-model) holding total weight, means, and co-moments. By contrast, `ridge` values and `feature_sets` affect only the [solve](../GLOSSARY.md#fitting-a-model), adding zero per-row Gram update cost.

The example below defines a 2 × 2 × 2 grid (eight grid points) plus both online selection [switches](../GLOSSARY.md#fitting-a-model):

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Generate 2,000 rows where y = x0 - x1 + noise on a unit-spaced clock t.
rng = np.random.default_rng(1)
n = 2_000
x0, x1, e = rng.standard_normal((3, n))
frame = pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": x0 - x1 + e})
frame.write_parquet("grid.parquet")

# Build an 8-point grid (2 half-lives x 2 ridge penalties x 2 feature sets) with online combiners.
grid = rp.spec.ewridge(
    "m", targets=["y"], features=["x0", "x1"],
    clock="t", gap_cap=5.0,                              # clock column and single-step decay cap
    half_life=[100.0, 1000.0],                           # 2 instances, each maintaining its own Gram
    ridge=[1e-6, 0.1],                                   # 2 solves sharing each instance's Gram
    feature_sets={"one": ["x0"], "both": ["x0", "x1"]},  # 2 subsets sharing each instance's Gram
    emit_selected=True,                                  # track the lowest-error grid point online
    emit_averaged=True,                                  # blend all grid points weighted by prior error
)
bank = rp.ModelBank([grid])
bank.fit(pl.scan_parquet("grid.parquet"))
# Inspect the learned state: only 2 Grams back all 8 grid points.
sums = bank.gram("m")
print(f"{len(sums)} Grams: " + ", ".join(f"{g['instance']} (weight_sum {g['weight_sum']:.1f})" for g in sums))
# List all 10 output slots (8 grid points plus selected and averaged).
slots = rp.spec.output_index(grid).filter(pl.col("field").str.starts_with("pred_"))
print(f"{slots.height} slots:")
for field, instance in slots.select("field", "instance").iter_rows():
    print(f"  {field:30} instance {instance}")
```

```text
2 Grams: @h100 (weight_sum 144.8), @h1000 (weight_sum 1082.4)
10 slots:
  pred_y__one_r0.000001@h100     instance @h100
  pred_y__one_r0.1@h100          instance @h100
  pred_y__both_r0.000001@h100    instance @h100
  pred_y__both_r0.1@h100         instance @h100
  pred_y__one_r0.000001@h1000    instance @h1000
  pred_y__one_r0.1@h1000         instance @h1000
  pred_y__both_r0.000001@h1000   instance @h1000
  pred_y__both_r0.1@h1000        instance @h1000
  pred_y__selected               instance None
  pred_y__averaged               instance None
```

The bank stores just two Grams for all eight grid points and emits ten prediction [slots](../GLOSSARY.md#grids) per row. Longer half-lives forget more slowly, producing a higher [`weight_sum`](../GLOSSARY.md#warm-up-and-readiness). See [Find an output field by what it holds](../how-to/find-an-output-field.md) for the exact slot naming convention.

**Not every list-valued or scalar parameter forms a grid.** `kalman`'s `coef_half_life` takes a list specifying one drift speed per coefficient rather than a grid. Meanwhile, `sgd`'s `learning_rate`, `holt`'s `trend_half_life`, and `bocpd`'s `hazard_rows` and `hazard` accept only a single value per spec. To sweep those parameters in one pass over the stream, pass multiple specs to the bank — which `rp.eval.grid_search` constructs automatically from `param_grid` ([Choose a setting that takes no list](../CALIBRATION.md#choose-a-setting-that-takes-no-list)).

## An instance: one half-life, with state of its own

**Each `half_life` in a spec creates one instance with independent state.** Inside each [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) (rows sharing one value of `group=`), the bank keeps one model per spec and one instance per `half_life`. Because exponential decay multiplies the state directly as the [clock](../GLOSSARY.md#time) advances, two half-lives cannot share one Gram. A spec with a single `half_life`, or one configured via [`lam`](../GLOSSARY.md#time) (decay factor per clock unit), has exactly one instance.

**Each instance is tagged by its half-life suffix.** The suffix reads `@h100` for `half_life=100` (or `@h10m` for a duration), and `""` when only one instance exists. That tag appears in the `instance` column of `bank.coef()` and `rheon.spec.output_index()`, and as the `instance` key in `bank.gram()`. Cross-instance slots such as `pred_y__selected` report `instance=None`.

## How a grid shares its work

**Within an instance, every `(ridge, feature_set)` combination solves from the same Gram.** `ewridge` maintains one [Gram](../GLOSSARY.md#fitting-a-model) of column means and co-moments per instance. Each `ridge` penalty simply adds to the diagonal before solving, and each `feature_set` slices its rows and columns from that same Gram. Updating the Gram happens once per row per instance regardless of how many ridge values or subsets are listed. Only explicitly named feature sets are solved, so a full-feature fit runs only if a set includes every feature. `lasso` shares its Gram across `penalties` the same way, solving each penalty via coordinate descent instead of factorization.

**Adding ridge values and feature sets increases solve count without increasing Gram update cost.** In `ewridge`, each row updates an instance's Gram in `O(k²)` time for `k` features and emits each grid point's prediction in `O(k)` time. Solving happens on the `solve_every` schedule, factoring a `k × k` system in `O(k³)` time (or `O(k²)` per coordinate-descent sweep in `lasso`). Under a finite half-life, the default schedule solves roughly every `half_life / 50` clock units once weight nears its steady level (and more frequently during warm-up). When a half-life spans many rows, extra grid points add little overhead. When a half-life spans only tens of rows — or under `half_life=float("inf")` or `lam`, where the default solves on every row — each grid point adds a solve every row or two.

**Instances within a group run in parallel across the bank's threads.** Only `drift_action="reset"` serializes them: when a detected [break](../GLOSSARY.md#fitting-a-model) ([Has it broken?](../DIAGNOSTICS.md#has-it-broken)) in any instance resets every instance in that group, they must run sequentially. On 20-feature `ewridge`, fitting five half-lives (500 to 2,500) took only 1.45× the wall time of fitting 500 alone ([Rows a second for each model](../PERFORMANCE.md#rows-a-second-for-each-model)).

**Even on a single thread, a half-life grid inside one spec beats separate specs.** Separate specs each extract columns from every [chunk](../GLOSSARY.md#the-model-bank-and-what-it-reads), step their own clocks, and build separate output columns. Benchmarking five half-lives (100 to 1,600) across 400,000 synthetic 5-feature rows via `ModelBank.fit_predict` on `threads=1` (best of five runs, Apple M4 Pro at load ~4, 2026-11-07) shows consistent savings:

| model | five specs | one spec with a grid | time saved |
|---|---:|---:|---:|
| `ewridge` | 0.512 s | 0.445 s | 13% |
| `kalman` (`coef_half_life=1000` fixed; grid varies standardization and residual variance) | 0.389 s | 0.325 s | 16% |
| `sgd` | 0.270 s | 0.209 s | 23% |
| `holt` (target level only, no features) | 0.185 s | 0.134 s | 28% |

## A slot: one prediction a spec writes

**Each spec emits one [slot](../GLOSSARY.md#grids) per target at every grid point, plus optional online combiners.** Every grid point's slot emits both a prediction and a residual, so three targets across eight grid points produce 24 grid-point slots. Enabling `emit_selected` adds one prediction-only slot per target tracking the grid point with the lowest prior [out-of-sample](out-of-sample.md) error. Enabling `emit_averaged` adds one more prediction-only slot blending every grid point weighted inversely by its excess error over the leader. In the opening example, eight grid points on one target plus both combiners produce ten slots. Both `rp.eval.metrics` and `rp.eval.grid_search` evaluate every slot and label it in their `slot` column.

## Why the best error over a grid is optimistic

**Picking the lowest error across a grid on one stretch of data overstates future accuracy.** Even though every slot's predictions are strictly out-of-sample, each slot's realized error equals its true expected error plus finite-sample noise. Taking the minimum selects whichever grid point benefited most from lucky noise — a bias that grows with grid size and shrinks with sample length.

The example below fits twenty identical feature sets that pair true signal `x0` with twenty pure-noise columns (`z0` through `z19`). Selecting the winner on the first half and scoring it on the second half exposes the optimism:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Generate 20,000 rows: y = x0 + noise, plus 20 unrelated noise columns z0..z19.
rng = np.random.default_rng(3)
n = 20_000
x0, e = rng.standard_normal((2, n))
z = rng.standard_normal((20, n))
pl.DataFrame({"x0": x0, **{f"z{j}": z[j] for j in range(20)}, "y": x0 + e}).write_parquet("noise.parquet")

# Fit 20 equivalent subsets (x0 plus one noise column each) in a single grid spec.
sets = {f"z{j}": ["x0", f"z{j}"] for j in range(20)}
features = ["x0", *(f"z{j}" for j in range(20))]
spec = rp.spec.ewridge("sets", targets=["y"], features=features, half_life=50.0, feature_sets=sets)
out = pl.scan_parquet("noise.parquet").rheon.fit_predict([spec]).collect()

# Pick the lowest-MSE slot on the first half and evaluate it on the second half.
first, second = rp.eval.metrics(out.head(n // 2), spec), rp.eval.metrics(out.tail(n // 2), spec)
pick = first.sort("mse").row(0, named=True)
later = second.filter(slot=pick["slot"])["mse"].item()
print(f"{pick['slot']} on the rows it was chosen on: mse {pick['mse']:.4f}, the average {first['mse'].mean():.4f}")
print(f"{pick['slot']} on the rows after: mse {later:.4f}, the average {second['mse'].mean():.4f}")
print(f"rank on the rows after: {(second['mse'] < later).sum() + 1} of 20")
```

```text
pred_y__z18 on the rows it was chosen on: mse 0.9946, the average 0.9964
pred_y__z18 on the rows after: mse 1.0298, the average 1.0302
rank on the rows after: 5 of 20
```

On the selection half, `z18` beats the 20-set average by 0.0018; on the subsequent half, that margin vanishes to 0.0004 (pure noise). On real data, this selection optimism blends invisibly with true model differences.

**Always separate selection from reporting.** Select a grid point on one span of rows and report its error on the following span. `rp.eval.grid_search` automates this walk-forward protocol by splitting the stream into spans, picking the winner from prior rows, and scoring that pick on the next span ([Calibrating a model](../CALIBRATION.md)).

**Online selection (`emit_selected`) carries this bias too.** It ranks every grid point by its exponentially weighted prior error, all at one memory (`selection_half_life`), so the noise two points share on a row cancels from their difference. What is left is each point's own luck, which a longer memory averages down and a shorter one lets through. Scored at each point's own half-life instead (`selection_half_life="own"`), the shortest is ranked on the fewest rows: on a stationary stream it was served on 41% of rows though a longer half-life had the lower error. Use `emit_selected` when the optimal configuration shifts over time, and `rp.eval.grid_search` when picking one fixed configuration to deploy ([Choose among a grid's settings as the stream runs](../how-to/choose-among-a-grid-online.md)).
