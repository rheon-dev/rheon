<!-- kind: how-to -->
# Track a column's quantiles

Monitor streaming percentiles (such as 99th-percentile latency, 1st-percentile returns, or median spreads) and the mean of the tail beyond each quantile in bounded memory without assuming any parametric distribution. Use `tdigest` for rank-accurate quantiles on signed data, over the whole history or under a half-life, or `ddsketch` for relative-error quantiles over sliding windows or half-lives.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipes (which build and save their own Parquet inputs).
- A numeric target column ordered by its [clock](../GLOSSARY.md#time). To keep an independent sketch per series, pass a `group` column ([Fit one model per group](fit-one-model-per-group.md)).
- Familiarity with [`rp.spec.tdigest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.tdigest) and [`rp.spec.ddsketch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ddsketch) parameters.

## Choose the sketch

Pick between the two streaming sketches based on error guarantee and whether old rows must expire:

| sketch | error guarantee | forgetting support | best suited for |
|---|---|---|---|
| `tdigest` | uniform in rank (within roughly `0.002` of rows at default `compression`) | `half_life`, or none | signed values or values near `0`: returns, residuals, spreads |
| `ddsketch` | relative to magnitude (within `0.78%` at default `relative_accuracy`) | `window_rows`, `window_size`, `half_life`, or none | positive values spanning scales: latencies, order sizes, prices, losses |

To track exponentially weighted skewness and kurtosis rather than quantiles, see `ewm_moments` in [Measure heavy tails](measure-heavy-tails.md#track-a-columns-skew-and-kurtosis). To estimate parametric tail quantiles, PIT scores, and expected shortfalls under decay, see [Fit a distribution to a target](fit-a-distribution-to-a-target.md).

## Track the quantiles of every row so far

`tdigest` merges all observed rows into a bounded set of weighted centroids controlled by `compression`, keeping state constant regardless of stream length.

1. **Specify target columns in `targets` and probabilities in `quantiles`.** Each level emits two fields before learning the row: `q<level>_<t>` (the quantile) and `es<level>_<t>` (the tail mean — lower tail for levels below `0.5`, upper tail for levels at or above `0.5`).
2. **Increase `compression` for tighter rank accuracy.** Setting `compression=200` halves the default `100` rank error while doubling centroid state. Levels closer to `0` or `1` than `sin²(π / compression) / 2` are refused upfront with the required `compression` named.
3. **Run the query.** Any level not yet resolved by the sample size reports null with `level_beyond_sample` (`0.05` and `0.95` activate at row `20`, while `0.01` and `0.99` activate at row `100`).

This recipe sketches `100,000` heavy-tailed Student-t(3) returns and verifies the final out-of-sample 1% and 99% quantiles and tail means against exact NumPy sorting:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 100,000 signed, heavy-tailed Student-t(3) returns.
rng = np.random.default_rng(21)
ret = rng.standard_t(3, 100_000)
pl.DataFrame({"ret": ret}).write_parquet("returns.parquet")

# Track 1% and 99% quantiles and tail means with t-digest across all prior rows.
spec = rp.spec.tdigest("tails", targets=["ret"], quantiles=[0.01, 0.99])
out = pl.scan_parquet("returns.parquet").rheon.fit_predict([spec]).collect()
tails = out["tails"].struct.unnest()
print(tails["withheld_reason"].value_counts().sort("count"))

# Compare the final row's pre-row sketch readings against exact quantiles of the prior 99,999 rows.
before = np.sort(ret[:-1])
k = int(0.01 * before.size)
last = tails.row(-1, named=True)
print(f"1%:  sketch {last['q0.01_ret']:.3f}, mean below {last['es0.01_ret']:.3f}; exact {before[k]:.3f}, {before[:k].mean():.3f}")
print(f"99%: sketch {last['q0.99_ret']:.3f}, mean above {last['es0.99_ret']:.3f}; exact {before[-k - 1]:.3f}, {before[-k:].mean():.3f}")
```

```text
shape: (2, 2)
┌─────────────────────┬───────┐
│ withheld_reason     ┆ count │
│ ---                 ┆ ---   │
│ cat                 ┆ u32   │
╞═════════════════════╪═══════╡
│ level_beyond_sample ┆ 99    │
│ null                ┆ 99901 │
└─────────────────────┴───────┘
1%:  sketch -4.568, mean below -6.836; exact -4.505, -6.955
99%: sketch 4.541, mean above 6.708; exact 4.516, 6.795
```

The first `99` rows report `level_beyond_sample` because fewer than `100` rows cannot identify a 1% tail. By row `100,000`, the 1% sketch quantile sits at `0.97%` empirical rank (`0.0003` rank error), and both tail means stay within `2%` of exact values — using at most `101` centroids and an `800`-row merge buffer.

## Track quantiles that follow a change

`ddsketch` stores logarithmic buckets and evicts rows exactly as they leave a hard window, so its quantiles reflect only the active window with bounded relative error.

1. **Use `ddsketch` with a hard window or decay.** Set `window_rows=5_000` for an exact trailing row count, `window_size` for a trailing clock span, or `half_life` for exponential decay.
2. **Tighten `relative_accuracy` when higher precision is needed** (such as `0.001`). Halving `relative_accuracy` doubles bucket count across the same value range.
3. **Run the query.** Every row reads its quantiles strictly from the active window before that row.

This recipe simulates `60,000` lognormal latencies (in milliseconds) that double at row `40,000`, comparing `ddsketch` under a `5,000`-row hard window against `ddsketch` with no window:

```python
# Simulate 60,000 lognormal latencies (ms) whose scale doubles at row 40,000.
lat = rng.lognormal(3.0, 0.5, 60_000) * np.where(np.arange(60_000) < 40_000, 1.0, 2.0)
pl.DataFrame({"latency_ms": lat}).write_parquet("latency.parquet")

# Compare 99th-percentile latency over the trailing 5,000 rows vs. all prior rows.
specs = [
    rp.spec.ddsketch("recent", targets=["latency_ms"], quantiles=[0.99], window_rows=5_000),
    rp.spec.ddsketch("all", targets=["latency_ms"], quantiles=[0.99]),
]
out = pl.scan_parquet("latency.parquet").rheon.fit_predict(specs).collect().with_row_index("row")
for row in (39_999, 41_000, 50_000):
    exact = np.quantile(lat[row - 5_000:row], 0.99)
    r, a = out["recent"][row], out["all"][row]
    print(f"row {row}: window {r['q0.99_latency_ms']:.1f} (exact {exact:.1f}), every row {a['q0.99_latency_ms']:.1f}")
```

```text
row 39999: window 63.3 (exact 63.7), every row 64.3
row 41000: window 89.3 (exact 89.7), every row 68.5
row 50000: window 126.0 (exact 126.5), every row 92.1
```

The 5,000-row sketch stays within `0.6%` of exact NumPy quantiles over those `5,000` rows (well inside its `0.78%` accuracy bound) and completes the shift once the window turns over. Meanwhile, the full-history sketch still lags at `92.1` by row `50,000` because 80% of its observations predate the regime shift.

## Key parameters

Balance quantile accuracy, window forgetting, and per-group state size across `tdigest` and `ddsketch` with these main parameters:

| parameter | default | effect |
|---|---|---|
| `quantiles` | required | Probability levels strictly between `0` and `1`; emits `q<level>_<t>` (quantile) and `es<level>_<t>` (tail mean). |
| `compression` (`tdigest`) | `100.0` (at least `10`) | Controls centroid budget and rank accuracy; doubling `compression` halves rank error while doubling centroid state. |
| `relative_accuracy` (`ddsketch`) | `tanh(1/128)` (`≈ 0.0078`) | Relative error guarantee on positive values; tightening it (such as `0.001`) increases bucket count. |
| `window_rows` / `window_size` (`ddsketch`) | `None` | Restricts buckets to a trailing row count or clock span, evicting expired rows cleanly; mutually exclusive. |
| `half_life` | `None` | Exponentially decays older rows: bucket counts on `ddsketch`, centroid weights on `tdigest`, on rows or on the clock. |
| `max_state_bytes` | `262144` (256 KiB) | Per-group cap on centroids, buckets, and hard-window rings (at most `max_total_bytes`); `ddsketch` collapses lowest buckets if exceeded. |

## Check the result

**Validate sketch readings against exact NumPy quantiles on an in-memory slice**, as shown in both recipes. `tdigest` should stay within roughly `0.002` in empirical rank, and `ddsketch` should stay within `relative_accuracy` of the exact value.

| what you see | what it means | what to do |
|---|---|---|
| `withheld_reason` reports `level_beyond_sample` | too few observations have arrived to identify the requested tail probability | wait; a quantile at level `p` (or `1 - p`) needs roughly `1/p` observations |
| `level_collapsed` on `ddsketch` | bucket count hit `max_state_bytes` and collapsed the lowest buckets | increase `max_state_bytes`, or relax `relative_accuracy` |
| a `tdigest` quantile reacts sluggishly to a level shift | without a half-life `tdigest` retains the entire stream with equal weight | give `half_life`, or switch to `ddsketch` with `window_rows` or `window_size` for a hard window |
| `ValueError` rejecting `window_rows` or `window_size` on `tdigest` | a merged centroid cannot subtract a row that leaves | give `half_life`, or switch to `ddsketch` |

When you want parametric tail models (such as Student's t, skewed-t, or Weibull quantiles, PIT values, and expected shortfall under decay), switch to `dist_fit` in [Fit a distribution to a target](fit-a-distribution-to-a-target.md). For higher-order streaming skewness and kurtosis, see [Track exponentially weighted moments](track-exponentially-weighted-moments.md).

## Next steps

Extend this workflow with related guides and references:

- [Fit a distribution to a target](fit-a-distribution-to-a-target.md) — estimate parametric quantiles, PIT scores, and tail risk with `dist_fit`.
- [Track exponentially weighted moments](track-exponentially-weighted-moments.md) — track streaming skewness, kurtosis, and cumulants with `ewm_moments`.
- [`tdigest` and `ddsketch` reference](../models/volatility-and-distributions.md#tdigest--where-do-this-columns-quantiles-stand) — centroid merging, bucket error bounds, and memory formulas.
- [Output fields for `tdigest`](../OUTPUTS.md#tdigest) and [`ddsketch`](../OUTPUTS.md#ddsketch) — exact field names, dtypes, and withholding rules.
