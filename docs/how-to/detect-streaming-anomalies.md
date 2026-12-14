<!-- kind: how-to -->
# Detect streaming anomalies

Flag unusual rows on nonlinear, ringed, or multi-modal streams where distance from a single center fails. Compare `half_space_trees` (fixed-memory bounded features) and `random_cut_forest` (adaptive bounds and multi-row shingling) side by side in one streaming pass.

## Prerequisites

Prepare the environment and choose the right detector for your input stream:

- rheon installed with Polars, plus NumPy to generate the synthetic example streams.
- One or more numeric [features](../GLOSSARY.md#the-model-bank-and-what-it-reads). Neither detector takes `targets`, `half_life`, or `lam`.
- Optional feature ranges for `half_space_trees` (`limits`, learned from the first window when omitted), or binary `0`/`1` weights if you pass a `weight` column to `random_cut_forest`.
- A [clock](../GLOSSARY.md#time) column and `gap_cap` if you use `random_cut_forest` with `shingle_size > 1` across session or feed gaps.

## Score non-Gaussian anomalies with both tree ensembles

Parametric Mahalanobis distance (`ew_cov`) assumes anomalies sit far from a single mean. When normal rows form a ring or separated clusters, an outlier at the empty center earns the smallest Mahalanobis distance in the stream. Both [`half_space_trees`](../models/bandits-anomalies.md#half_space_trees--streaming-half-space-trees-anomaly-detection) and [`random_cut_forest`](../models/bandits-anomalies.md#random_cut_forest--robust-random-cut-forest-anomaly-detection) isolate sparse regions directly and emit an [out-of-sample](../explanation/out-of-sample.md) `score` before learning each row.

1. **Choose `half_space_trees` when fixed memory and continuous weights matter.** Leave `limits` unset to learn feature bounds from the first window automatically, or supply explicit `(lo, hi)` ranges when domain bounds are known upfront. Its bounded `score` lies in `[0, 1]` and stays invariant to positive weight rescaling.
2. **Choose `random_cut_forest` when feature scales are unknown or drift.** Each tree maintains a FIFO ring of `tree_size` points partitioned by bounding-box cuts and outputs mean collusive displacement (`score` from `0` up to `tree_size`).
3. **Pass `seed` on both specs** so Philox random draws stay deterministic across chunk cuts and state saves.
4. **Filter out [warm-up](../GLOSSARY.md#warm-up-and-readiness) rows where `withheld_reason` is non-null.** `half_space_trees` withholds its first `window_rows` positive-weight rows with `withheld_reason = "below_warm_rows"`, and either model withholds rows below `min_weight` with `"below_min_weight"`.
5. **Flag rows whose `score` exceeds a high quantile of normal stream scores.**

This example places points on a ring of radius 3 and plants four outliers at the empty origin `(0, 0)`, comparing `half_space_trees` and `random_cut_forest` against `ew_cov`'s `mahal`:

<details>
<summary>Generate synthetic input data (<code>ring.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate points on a ring of radius 3 and plant four outliers at the empty origin (0, 0).
rng = np.random.default_rng(4)
n = 5_000
angle = rng.uniform(0, 2 * np.pi, n)
u = 3.0 * np.cos(angle) + 0.2 * rng.standard_normal(n)
v = 3.0 * np.sin(angle) + 0.2 * rng.standard_normal(n)
center = [1_500, 2_500, 3_500, 4_500]
u[center], v[center] = 0.0, 0.0
pl.DataFrame({"u": u, "v": v}).write_parquet("ring.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1 to 3. Configure both tree ensembles beside ew_cov in one streaming bank.
specs = [
    rp.spec.half_space_trees(
        "hst", features=["u", "v"],
        limits={"u": (-5.0, 5.0), "v": (-5.0, 5.0)},
        n_trees=10, height=8, window_rows=250, seed=1,
    ),
    rp.spec.random_cut_forest(
        "rcf", features=["u", "v"],
        n_trees=40, tree_size=256, min_weight=32.0, seed=1,
    ),
    rp.spec.ew_cov(
        "mv", features=["u", "v"], half_life=1_000.0,
        stats=["mahal"], precision_prior=1e-6,
    ),
]
out = pl.scan_parquet("ring.parquet").with_row_index("row").rheon.fit_predict(specs).collect()

# 4. Inspect warm-up withholding counts from withheld_reason.
hst_warm = out.select((pl.col("hst").struct.field("withheld_reason") == "below_warm_rows").sum()).item()
rcf_warm = out.select((pl.col("rcf").struct.field("withheld_reason") == "below_min_weight").sum()).item()
print(f"withheld rows: hst {hst_warm} (below_warm_rows), rcf {rcf_warm} (below_min_weight)")

# 5. Compare normal score quantiles against the planted center anomalies.
scored = out.select(
    "row",
    hst=pl.col("hst").struct.field("score"),
    rcf=pl.col("rcf").struct.field("score"),
    mahal=pl.col("mv").struct.field("mahal"),
)
ready = scored.filter(pl.col("hst").is_not_null())
normal = ready.filter(~pl.col("row").is_in(center))
anomalies = ready.filter(pl.col("row").is_in(center))
for col in ("hst", "rcf", "mahal"):
    print(
        f"{col:5}: normal median {normal[col].median():.3f}, "
        f"normal p99 {normal[col].quantile(0.99):.3f}, "
        f"anomaly min {anomalies[col].min():.3f}"
    )

# Rank each planted anomaly by the share of stream rows scoring higher.
higher = scored.with_columns(
    (1 - pl.col(c).rank() / pl.col(c).count()).alias(c) for c in ("hst", "rcf", "mahal")
)
for r in higher.filter(pl.col("row").is_in(center)).iter_rows(named=True):
    print(f"row {r['row']}: share scoring higher: hst {r['hst']:.1%}, rcf {r['rcf']:.1%}, mahal {r['mahal']:.1%}")
```

```text
withheld rows: hst 250 (below_warm_rows), rcf 32 (below_min_weight)
hst  : normal median 0.960, normal p99 0.981, anomaly min 0.979
rcf  : normal median 4.059, normal p99 12.495, anomaly min 17.535
mahal: normal median 1.411, normal p99 1.653, anomaly min 0.022
row 1500: share scoring higher: hst 2.7%, rcf 0.4%, mahal 100.0%
row 2500: share scoring higher: hst 4.1%, rcf 0.5%, mahal 100.0%
row 3500: share scoring higher: hst 0.1%, rcf 0.3%, mahal 99.9%
row 4500: share scoring higher: hst 0.1%, rcf 0.4%, mahal 99.9%
```

Both tree detectors isolate every planted center point: `random_cut_forest` puts all four in the top `0.5%` (minimum anomaly score `17.535` vs. `12.495` normal 99th percentile), and `half_space_trees` places them in the top `4.1%` (and top `0.1%` on later windows). Because the ring's mean sits at `(0, 0)`, `mahal` ranks them as the least anomalous rows in the stream (`99.9%` to `100.0%` of rows score higher).

On a radius-3 ring with six interior and six exterior anomalies, `ew_cov`'s `mahal` misses every center point while `random_cut_forest` flags all twelve above the normal 99th percentile:

![Ring stream anomaly detection comparing ew_cov Mahalanobis distance with random_cut_forest](../assets/ring-anomalies.svg)

## Detect sequence anomalies with shingling

Single-row detectors miss a stuck sensor or phase break whose individual values stay inside the normal marginal range. Setting `shingle_size > 1` on `random_cut_forest` concatenates the last `shingle_size` consecutive learned rows into one joint vector so broken patterns stand out immediately.

1. **Set `shingle_size` to the sequence length** of the pattern you expect to monitor (for example, `4` consecutive ticks).
2. **Pass `clock` and `gap_cap`** when gaps can occur. Any gap exceeding `gap_cap` or session change clears the shingle buffer and withholds `shingle_size - 1` rows with `withheld_reason = "below_warm_rows"`.
3. **Pass binary `0`/`1` values in `weight`** if some rows should be evaluated without entering the trees. A zero-weight row emits a score without changing `weight_sum` or mutating the forest.

This example runs a periodic sine wave with a clock gap at row 600 and a four-row freeze at `0.0` (rows `900` through `903`). Row `903` carries weight `0` to predict it without inserting it into the trees:

```python
# Set up the clock with a gap past gap_cap at row 600.
rng = np.random.default_rng(11)
n = 1_200
t = np.arange(n, dtype=float)
t[600:] += 100.0
# Build a periodic sine wave, inject a 4-row freeze at 0.0, and mark row 903 weight-0.
wave = np.sin(2 * np.pi * np.arange(n) / 16.0) + 0.03 * rng.standard_normal(n)
wave[900:904] = 0.0
w = np.ones(n, dtype=float)
w[903] = 0.0
pl.DataFrame({"t": t, "x": wave, "w": w}).write_parquet("wave.parquet")

# 1 to 3. Compare unshingled (shingle_size=1) and 4-row shingled random_cut_forest.
specs = [
    rp.spec.random_cut_forest(
        "rcf1", features=["x"], shingle_size=1, tree_size=256,
        clock="t", gap_cap=10.0, weight="w", seed=2,
    ),
    rp.spec.random_cut_forest(
        "rcf4", features=["x"], shingle_size=4, tree_size=256,
        clock="t", gap_cap=10.0, weight="w", seed=2,
    ),
]
wout = pl.scan_parquet("wave.parquet").with_row_index("row").rheon.fit_predict(specs).collect()

# Inspect shingle warm-up rows at stream start and after the row-600 clock gap.
wr4 = wout["rcf4"].struct.field("withheld_reason")
print("rcf4 withheld (below_warm_rows):", wout.filter(wr4 == "below_warm_rows")["row"].to_list())

# Compare normal 99th-percentile scores against peak scores during the freeze.
normal_mask = (pl.col("row") >= 256) & (~pl.col("row").is_between(595, 610)) & (~pl.col("row").is_between(895, 910))
for label, col in [("shingle=1", "rcf1"), ("shingle=4", "rcf4")]:
    df_s = wout.select("row", score=pl.col(col).struct.field("score"))
    med = df_s.filter(normal_mask)["score"].median()
    p99 = df_s.filter(normal_mask)["score"].quantile(0.99)
    peak = df_s.filter(pl.col("row").is_between(900, 905))["score"].max()
    print(f"{label}: normal median {med:.2f}, p99 {p99:.2f}, freeze peak {peak:.2f}")

# Confirm that row 903 (weight=0) emits a score without incrementing weight_sum.
ws = wout["rcf4"].struct.field("weight_sum")
sc = wout["rcf4"].struct.field("score")
print(f"row 903 (weight=0): score {sc[903]:.2f}, weight_sum before {ws[903]:.0f}, after {ws[904]:.0f}")
```

```text
rcf4 withheld (below_warm_rows): [0, 1, 2, 600, 601, 602]
shingle=1: normal median 3.49, p99 17.22, freeze peak 3.58
shingle=4: normal median 3.66, p99 9.28, freeze peak 22.72
row 903 (weight=0): score 14.90, weight_sum before 903, after 903
```

Because `0.0` lies at the center of the wave's marginal range, `shingle_size=1` assigns a peak score of `3.58` (near its median). With `shingle_size=4`, the flat four-row pattern spikes to `22.72`, more than twice the normal 99th percentile (`9.28`). Rows `[0, 1, 2]` and `[600, 601, 602]` are cleanly withheld until four consecutive rows fill the shingle buffer.

## Key parameters

Both detectors forget through fixed-size windows rather than exponential decay, so `half_life` and `lam` are refused. Tune these main parameters to balance sensitivity, window length, and per-group memory:

| parameter | default | effect |
|---|---|---|
| `limits` (`half_space_trees`) | `None` (learned from the first window) | Optional `(lo, hi)` workspace interval per column. Omitted columns learn bounds from the withheld first window; explicit `limits` fix bounds upfront and warn once if first-window values fall outside them. |
| `window_rows` (`half_space_trees`) | `250` | Positive-weight rows per tumbling window. Also sets how many initial rows are withheld with `below_warm_rows`. |
| `window_size` (`half_space_trees`) | off | The tumbling window as a span of the clock (a number of units, or a duration such as `"1h"`) in place of `window_rows`, refused beside it. The first window starts at the first learned row; a row at least one window past the start swaps the profiles before it is evaluated. |
| `height` (`half_space_trees`) | `8` (`1` to `16`) | Depth of each full binary tree. Deeper trees separate finer regions but double node memory per extra level. |
| `n_trees` | `10` (`half_space_trees`), `40` (`random_cut_forest`) | Ensemble size. More trees reduce score variance across random splits while scaling work and state linearly. |
| `tree_size` (`random_cut_forest`) | `256` (at least `2`) | Points held in each tree's FIFO sliding ring before evicting the oldest point. Larger rings retain longer history at higher memory cost. |
| `shingle_size` (`random_cut_forest`) | `1` | Consecutive learned rows concatenated into each point vector. Values above `1` catch sequence anomalies and reset across `gap_cap` or session changes. |
| `max_state_bytes` | `262144` (256 KiB; larger if default RCF needs it) | Per-group nominal state cap (at most `max_total_bytes`). Increase it when requesting taller `half_space_trees` or wider shingled `random_cut_forest` ensembles. |
| `min_weight` | `0.0` | Minimum `weight_sum` required before emitting scores. Set `min_weight` on `random_cut_forest` to withhold noisy scores while trees fill. |

## Check the result

Plant synthetic anomalies inside an empty region of your feature space (or a flat subsequence for shingled models) and verify that anomaly scores clearly exceed the 99th percentile of normal scores.

| what you see | what it means | what to do |
|---|---|---|
| `half_space_trees` warns that values fell outside configured `limits` or scores invert | Explicit `limits` did not cover the feature range, sending out-of-range rows to boundary leaves | Omit `limits` to learn bounds from the first window, or widen `limits` to cover each feature's range |
| `half_space_trees` `score` is null on the first rows (`below_warm_rows`) | No reference profile exists until the first `window_rows` positive-weight rows tumble | Wait past `window_rows` rows, or shorten `window_rows` |
| `random_cut_forest` refuses a row weight | Trees count discrete points and accept only `0` or `1` weights | Drop fractional weights, binarize them to `0`/`1`, or switch to `half_space_trees` |
| `random_cut_forest` emits nulls mid-stream (`below_warm_rows`) | With `shingle_size > 1`, a clock gap past `gap_cap` or a session change cleared the shingle buffer | Wait `shingle_size - 1` rows after breaks, or widen `gap_cap` if the gap was normal |
| `ValueError` naming `max_state_bytes` | Chosen `n_trees`, `height`, `tree_size`, or `shingle_size` exceeds the per-group state budget | Increase `max_state_bytes` (at most `max_total_bytes`) or trim tree depth, size, or count |

For a correlated Gaussian cloud where parametric Mahalanobis distance and `loglik` tuning fit best, switch to `ew_cov` in [Flag joint outliers](flag-joint-outliers.md) or `gmm` in [Cluster rows with a Gaussian mixture](cluster-with-a-gaussian-mixture.md).

## Next steps

Extend this workflow with these related guides and references:

- [Flag joint outliers](flag-joint-outliers.md) — use `ew_cov`'s Mahalanobis distance, online `mahal_quantiles`, and `loglik` on correlated unimodal streams.
- [Bandits and anomaly detection](../models/bandits-anomalies.md#half_space_trees--streaming-half-space-trees-anomaly-detection) — update equations, state footprint formulas, and determinism details for `half_space_trees` and `random_cut_forest`.
- [Output fields for `half_space_trees`](../OUTPUTS.md#half_space_trees) and [`random_cut_forest`](../OUTPUTS.md#random_cut_forest) — exact output field types and null rules.
- [Bound memory](bound-memory.md) — cap total state across groups when running wide tree ensembles.
