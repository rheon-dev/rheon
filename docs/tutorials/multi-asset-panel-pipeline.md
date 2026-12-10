<!-- kind: tutorial -->
# Build a streaming multi-asset panel pipeline

Build an end-to-end streaming panel workflow over four assets across two trading days. You will generate raw one-minute Parquet files, compute causal window and cross-sectional features, and fit an embargoed hierarchical [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads). Then you will save both stages atomically, resume on day 2 with exact equivalence to one uninterrupted pass, and [serve](../GLOSSARY.md#saving-and-serving) feature-only rows without mutating saved [state](../GLOSSARY.md#saving-and-serving).

To run the code, install rheon with Polars and NumPy via `pip install "rheon[polars,numpy]"`. Run all five steps in the same Python process inside a writable directory.

Four core terms appear throughout the steps:

- A **[window run](../GLOSSARY.md#fitting-a-model)** evaluates causal per-group and cross-sectional expressions (column computations such as differences and decayed means) chunk by chunk with its own savable state.
- A **[group](../GLOSSARY.md#the-model-bank-and-what-it-reads)** splits a stream by group key (such as asset symbol) so the bank fits one independent model per asset in one pass.
- An **[embargo](../GLOSSARY.md#time)** predicts each row on arrival and holds learning until its forward target matures after a fixed clock delay.
- A **pipeline checkpoint** bundles a window run's state and a bank's state into one atomic file so both stages [resume](../GLOSSARY.md#saving-and-serving) from the exact same row.

## 1. Write two days of multi-asset Parquet files

Generate two trading days (`2024-01-02` and `2024-01-03`, from 09:30 to 16:00 at one-minute spacing) for four assets (`A`, `B`, `C`, `D`) and write `day1.parquet` and `day2.parquet`. Each asset's one-minute return (`ret`) combines a shared market component with idiosyncratic noise. Its five-minute forward [target](../GLOSSARY.md#the-model-bank-and-what-it-reads) (`fwd_5m`) responds to both its own trailing momentum (planted slopes `0.25`, `0.50`, `0.75`, and `1.00`) and the prior minute's market move (`0.60`). Sort each file globally by `(ts, symbol)` so simultaneous peers arrive together at each timestamp:

```python
from datetime import datetime

import numpy as np
import polars as pl

from rheon import polars as rp

# Configure four symbols with planted asset slopes on own momentum and a shared market slope.
rng = np.random.default_rng(42)
symbols = ["A", "B", "C", "D"]
own_slopes = {"A": 0.25, "B": 0.50, "C": 0.75, "D": 1.00}
mkt_slope = 0.60
alpha = 1.0 - 0.5 ** (1.0 / 10.0)

# Generate two trading days (09:30 to 16:00, 1 row/min) and write one Parquet file per day.
for day_idx, day_num in enumerate([2, 3], start=1):
    stamps = pl.datetime_range(
        datetime(2024, 1, day_num, 9, 30),
        datetime(2024, 1, day_num, 16, 0),
        "1m",
        closed="left",
        eager=True,
    )
    n = len(stamps)
    mkt = rng.normal(0.0, 1.0, n)
    mkt_lag = np.concatenate([[0.0], mkt[:-1]])
    frames = []
    # Build each asset's 1-minute return and trailing momentum.
    for sym in symbols:
        r = 0.7 * mkt + rng.normal(0.0, 0.8, n)
        ew = np.empty(n)
        ew[0] = r[0]
        for i in range(1, n):
            ew[i] = alpha * r[i] + (1.0 - alpha) * ew[i - 1]
        # Combine planted asset momentum and lagged market return into fwd_5m.
        fwd_5m = own_slopes[sym] * ew + mkt_slope * mkt_lag + rng.normal(0.0, 0.4, n)
        frames.append(pl.DataFrame({
            "ts": stamps,
            "day": stamps.dt.date(),
            "symbol": [sym] * n,
            "ret": r,
            "fwd_5m": fwd_5m,
        }))
    # Sort globally by (ts, symbol) so simultaneous peers share each timestamp.
    pl.concat(frames).sort("ts", "symbol").write_parquet(f"day{day_idx}.parquet")

# Print row counts and timestamp spans for both daily files.
for name in ("day1.parquet", "day2.parquet"):
    meta = pl.scan_parquet(name).select(
        rows=pl.len(),
        n_sym=pl.col("symbol").n_unique(),
        first=pl.col("ts").min(),
        last=pl.col("ts").max(),
    ).collect().row(0, named=True)
    print(f"{name}: {meta['rows']} rows, {meta['n_sym']} symbols, {meta['first']:%Y-%m-%d %H:%M} to {meta['last']:%H:%M}")
```

```text
day1.parquet: 1560 rows, 4 symbols, 2024-01-02 09:30 to 15:59
day2.parquet: 1560 rows, 4 symbols, 2024-01-03 09:30 to 15:59
```

Each daily Parquet file holds 1,560 rows (390 minutes across four assets) ordered globally by timestamp.

## 2. Build causal window and cross-sectional features

Build three streaming [features](../GLOSSARY.md#the-model-bank-and-what-it-reads) lazily over `day1.parquet` with `rp.stream.with_windows`:

- `mom` computes a 10-minute exponentially weighted mean (`rp.ops.ewm_mean`) per asset.
- `ret_z` standardizes each asset's return by its 30-minute mean and standard deviation (`rp.ops.ewm_mean` and `rp.ops.ewm_std`).
- `mkt_lag` computes the previous minute's cross-sectional mean return via `rp.ops.cross_mean("ret", closed="left")`.

Passing `closed="left"` on `cross_mean` keeps `mkt_lag` strictly causal by reading only the preceding timestamp rather than simultaneous peers. Setting `max_total_bytes=4 << 20` caps the window run's memory across groups at 4 MiB. Inspect the lazy schema and one timestamp's rows at 10:00:

```python
# Declare causal per-symbol window features and a lagged cross-sectional market return.
win_opts = dict(
    mom=rp.ops.ewm_mean("ret", half_life="10m"),
    ret_z=(pl.col("ret") - rp.ops.ewm_mean("ret", half_life="30m")) / rp.ops.ewm_std("ret", half_life="30m"),
    mkt_lag=rp.ops.cross_mean("ret", closed="left"),   # previous minute's cross-section (strictly causal)
    clock="ts",
    gap_cap="5m",
    group="symbol",
    session="day",
    max_total_bytes=4 << 20,                           # cap window state across groups at 4 MiB
)
day1_features = rp.stream.with_windows(pl.scan_parquet("day1.parquet"), **win_opts)
print("columns:", day1_features.collect_schema().names())

# Inspect all four symbols at 10:00 on day 1.
sample = day1_features.filter(pl.col("ts") == datetime(2024, 1, 2, 10, 0)).collect()
for sym, ret, mom, ret_z, mkt_lag in sample.select("symbol", "ret", "mom", "ret_z", "mkt_lag").iter_rows():
    print(f"  {sym}  ret {ret:6.3f}  mom {mom:6.3f}  ret_z {ret_z:6.3f}  mkt_lag {mkt_lag:6.3f}")
```

```text
columns: ['ts', 'day', 'symbol', 'ret', 'fwd_5m', 'mom', 'ret_z', 'mkt_lag']
  A  ret  1.573  mom -0.021  ret_z  1.845  mkt_lag  0.633
  B  ret  0.441  mom  0.094  ret_z  0.832  mkt_lag  0.633
  C  ret  1.636  mom  0.206  ret_z  1.987  mkt_lag  0.633
  D  ret  0.944  mom  0.143  ret_z  1.341  mkt_lag  0.633
```

At 10:00, every asset receives its own trailing `mom` and `ret_z` alongside the shared prior-minute `mkt_lag` (`0.633`).

## 3. Fit an embargoed multi-asset bank and checkpoint the pipeline

Chain the window stage into a two-[spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) bank over day 1. The pooled `parent` spec fits one `ewridge` across every asset. The grouped `panel` spec (`group="symbol"`, `prior_from="parent"`, `prior_weight=25.0`, `prior_include_intercept=False`) shrinks each asset's slopes toward `parent` while fitting each asset's own intercept.

Both specs share the same [clock](../GLOSSARY.md#time) and delay policy:

- `clock="ts"`, `half_life="4h"`, and `gap_cap="5m"` track recent relationships along timestamp `ts` without letting overnight pauses erase history.
- `session="day"` and `session_gap="1m"` age weights by one minute at each daily boundary instead of resetting.
- `embargo="5m"` holds each row's target for five minutes on both `parent` and `panel` so the parent never learns ahead of its children.
- `standardize=True` puts `prior_weight=25.0` on a consistent row-count scale regardless of feature units.
- `max_total_bytes=8 << 20` on `.rheon.fit_predict` enforces an explicit 8 MiB bank-wide memory cap.

Run day 1, bundle both stage states atomically into `panel.checkpoint` via `rp.stream.save_checkpoint`, inspect day-1 slopes and memory use, and save a standalone serving copy with `bank.save("panel.state")`:

```python
# Define a pooled parent spec and a per-symbol child spec shrunk toward the parent.
common = dict(
    targets=["fwd_5m"],
    features=["mom", "ret_z", "mkt_lag"],
    clock="ts",
    half_life="4h",
    gap_cap="5m",
    session="day",
    session_gap="1m",
    embargo="5m",
    standardize=True,
)
parent = rp.spec.ewridge("parent", **common)
panel = rp.spec.ewridge(
    "panel",
    **common,
    group="symbol",
    prior_from="parent",
    prior_weight=25.0,
    prior_include_intercept=False,
)
specs = [parent, panel]

# Stream day 1 through both stages, saving each stage's state under an 8 MiB bank cap.
day1_out = (
    rp.stream.with_windows(pl.scan_parquet("day1.parquet"), **win_opts, save_state="windows.state")
    .rheon.fit_predict(specs, save_state="bank.state", max_total_bytes=8 << 20)
    .collect()
)

# Bundle both stage states into one atomic file and export panel.state for serving.
rp.stream.save_checkpoint("panel.checkpoint", {"windows": "windows.state", "bank": "bank.state"})
bank = rp.ModelBank.load("bank.state")
bank.save("panel.state")

# Inspect live memory use and compare day-1 momentum slopes against planted truth.
print(f"day 1 bank: {bank}, live state {bank.total_bytes()} bytes")
parent_mom = bank.coef().filter(pl.col("spec") == "parent", pl.col("term") == "mom")["coef"].item()
print(f"  parent mom slope: {parent_mom:.3f}")
panel_mom = bank.coef().filter(pl.col("spec") == "panel", pl.col("term") == "mom").sort("group")
for sym, coef in panel_mom.select("group", "coef").iter_rows():
    print(f"  symbol {sym} mom slope: {coef:.3f} (planted {own_slopes[sym]:.2f})")
```

```text
day 1 bank: ModelBank(['parent', 'panel'], groups=4, rows_fed=1560), live state 15376 bytes
  parent mom slope: 0.504
  symbol A mom slope: 0.165 (planted 0.25)
  symbol B mom slope: 0.481 (planted 0.50)
  symbol C mom slope: 0.551 (planted 0.75)
  symbol D mom slope: 0.963 (planted 1.00)
```

After day 1, the entire two-spec, four-group bank occupies `15,376` bytes in memory (well below the 8 MiB cap), including rows still buffered under the five-minute embargo. The pooled `parent` estimates a `0.504` momentum slope while the per-symbol `panel` models separate clearly across assets `A` through `D` in the exact order of their planted slopes (`0.25` to `1.00`).

## 4. Resume on day 2 and verify exact equivalence

Restore both stages together from `panel.checkpoint` using `rp.stream.load_checkpoint`, then process `day2.parquet`. `rp.stream.with_windows` accepts raw stage bytes directly in `load_state=`, while `.rheon.fit_predict` takes `rp.ModelBank.load_bytes(stages["bank"])`. Refresh the atomic file and export the two-day bank to `panel.state` for live serving. Verify that the resumed two-day run matches one uninterrupted pass over both Parquet files to the bit:

```python
# Reload both stage states from the atomic file and resume on day 2.
stages = rp.stream.load_checkpoint("panel.checkpoint")
day2_out = (
    rp.stream.with_windows(
        pl.scan_parquet("day2.parquet"),
        **win_opts,
        load_state=stages["windows"],
        save_state="windows.state",
    )
    .rheon.fit_predict(
        specs,
        load_state=rp.ModelBank.load_bytes(stages["bank"]),
        save_state="bank.state",
        max_total_bytes=8 << 20,
    )
    .collect()
)

# Save the refreshed two-stage file and export the two-day bank to panel.state for serving.
rp.stream.save_checkpoint("panel.checkpoint", {"windows": "windows.state", "bank": "bank.state"})
rp.ModelBank.load("bank.state").save("panel.state")

# Run one uninterrupted pass across both files as the reference.
one_pass = (
    rp.stream.with_windows(
        pl.concat([pl.scan_parquet("day1.parquet"), pl.scan_parquet("day2.parquet")]),
        **win_opts,
    )
    .rheon.fit_predict(specs, max_total_bytes=8 << 20)
    .collect()
)

# Verify exact equivalence on every feature and panel prediction.
resumed = pl.concat([day1_out, day2_out])
feat_diff = max((resumed[c] - one_pass[c]).abs().max() for c in ("mom", "ret_z", "mkt_lag"))
pred_res = resumed["panel"].struct.field("pred_fwd_5m")
pred_one = one_pass["panel"].struct.field("pred_fwd_5m")
print(f"resumed rows: {day1_out.height} + {day2_out.height} = {resumed.height}")
print(f"max feature abs diff: {feat_diff}")
print(f"max prediction abs diff: {(pred_res - pred_one).abs().max()}, exact match: {pred_res.equals(pred_one)}")
```

```text
resumed rows: 1560 + 1560 = 3120
max feature abs diff: 0.0
max prediction abs diff: 0.0, exact match: True
```

Across all 3,120 rows, both the causal window features and the embargoed hierarchical predictions match a single uninterrupted pass with maximum absolute difference `0.0` (`exact match: True`). Even rows still held in the five-minute embargo queue at the close of day 1 carry seamlessly across the save boundary.

## 5. Serve live feature-only rows from the saved bank

Write two new morning timestamps (`2024-01-04 09:30` and `09:31`) holding only the clock, session, group, and feature columns—without `fwd_5m`—to `live.parquet`. Serve predictions lazily with `.rheon.predict("panel.state")` and expand all [output column](../GLOSSARY.md#what-a-bank-writes) [fields](../GLOSSARY.md#what-a-bank-writes) with `.rheon.unnest("panel.state", separator="__")`:

```python
# Write two new morning timestamps containing only features (no fwd_5m target column).
live = pl.DataFrame({
    "ts": [datetime(2024, 1, 4, 9, 30)] * 4 + [datetime(2024, 1, 4, 9, 31)] * 4,
    "day": [datetime(2024, 1, 4).date()] * 8,
    "symbol": symbols * 2,
    "mom": [0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5],
    "ret_z": [0.2, -0.2, 0.2, -0.2, -0.1, 0.1, -0.1, 0.1],
    "mkt_lag": [0.4] * 4 + [-0.4] * 4,
})
live.write_parquet("live.parquet")

# Serve predictions from panel.state without learning and verify constant weight_sum.
served = (
    pl.scan_parquet("live.parquet")
    .rheon.predict("panel.state")
    .rheon.unnest("panel.state", separator="__")
    .collect()
)
for ts, sym, pred, w in served.select("ts", "symbol", "panel__pred_fwd_5m", "panel__weight_sum").iter_rows():
    print(f"{ts:%H:%M}  {sym}  pred_fwd_5m {pred:6.3f}  weight_sum {w:6.2f}")
```

```text
09:30  A  pred_fwd_5m  0.317  weight_sum 309.33
09:30  B  pred_fwd_5m  0.531  weight_sum 309.33
09:30  C  pred_fwd_5m  0.549  weight_sum 309.33
09:30  D  pred_fwd_5m  0.698  weight_sum 309.33
09:31  A  pred_fwd_5m -0.331  weight_sum 309.33
09:31  B  pred_fwd_5m -0.518  weight_sum 309.33
09:31  C  pred_fwd_5m -0.525  weight_sum 309.33
09:31  D  pred_fwd_5m -0.707  weight_sum 309.33
```

Given identical positive inputs at 09:30, predicted returns increase from asset `A` (`0.317`) to asset `D` (`0.698`), mirroring their learned slopes. Because serving never mutates the saved state, `weight_sum` stays fixed at `309.33` on every asset and across both timestamps.

## Where to go next

Adapt each stage of this multi-asset pipeline to your own stream using the guide that matches your goal:

| goal | guide |
|---|---|
| bundle multiple stateful stream stages into one atomic file | [Checkpoint a pipeline of stages](../how-to/checkpoint-a-pipeline-of-stages.md) |
| tune hierarchical shrinkage weights between parent and child specs | [Shrink each group's fit toward a parent](../how-to/shrink-each-groups-fit-toward-a-parent.md) |
| compute causal cross-sectional means, ranks, and spreads across peers | [Compare each group with the others](../how-to/compare-each-group-with-the-others.md) |
| delay learning with `embargo` or per-row `label_clock` timestamps | [Learn targets known late](../how-to/learn-targets-known-late.md) |
| enforce `max_total_bytes`, `max_state_bytes`, and Polars read-ahead caps | [Bound a run's memory](../how-to/bound-memory.md) |
| serve predictions from Python frames, queries, or the command line | [Serve from a saved state](../how-to/serve-from-a-saved-state.md) |
| review exact guarantees across every save, load, serve, and resume step | [Saved states: what each step guarantees](../STATE-WORKFLOW.md) |
