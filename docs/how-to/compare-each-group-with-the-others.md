<!-- kind: how-to -->
# Compare each group with the others

Compute streaming cross-sectional features across groups sharing a timestamp—including market-demeaned returns, z-scores, ranks, medians, and spreads against an index—with `rp.ops.cross_*`. Pass `closed="left"` to lag by one instant so every feature is strictly causal.

## Prerequisites

Prepare the library and a globally clock-ordered multi-group stream:

- rheon installed with Polars, plus NumPy for the self-contained recipe data.
- A [clock](../GLOSSARY.md#time) column and a `group` column sorted in clock order across all groups so rows sharing a timestamp arrive together ([Put rows in clock order](put-rows-in-clock-order.md)).
- Familiarity with `.rheon.with_windows` ([Make features that look back over the stream](make-window-features.md)).

## Read each row against its instant

Every cross operator aggregates all groups' rows at one clock timestamp and broadcasts that statistic back to each row of that timestamp. Under the default `closed="right"`, each row reads its own timestamp and emits as soon as the next timestamp begins (or the stream ends).

1. **Call `.rheon.with_windows` with `clock`, `gap_cap`, and `group`.** Use `rp.ops.cross_mean`, `cross_std`, `cross_rank`, and `cross_quantile` over the target column.
2. **Compose standard Polars arithmetic around them,** such as `pl.col("r") - rp.ops.cross_mean("r")` for cross-sectional excess returns.
3. **Use `cross_quantile("r", 0.5)` instead of `cross_mean`** when single-stock outliers should not pull the center.
4. **Pass `weight=` to exclude specific rows from the cross-section** (such as an index row alongside stocks). Zero-weight rows still receive the cross-sectional output, and nonzero weights outside `[1e-100, 1e100]` are treated as weight `0` ([the range of numbers](../DATA-QUALITY.md#the-range-of-numbers)).
5. **Broadcast one reference group's value across every row with `rp.ops.cross_ref("r", where=...)`.**
6. **Pass `carry=True` when groups do not all print at each timestamp,** so each timestamp reads every group's latest row, and `max_age=` to let a stale value leave. `rp.ops.cross_min` and `cross_max` read the extremes.

This self-contained recipe generates 2,000 timestamps for 20 stocks plus an index `"IDX"` (where every stock loads on both the contemporaneous index and its 1-step lag) and computes four cross-sectional features:

<details>
<summary>Generate synthetic input data (<code>panel.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 2,000 timestamps of 20 stocks and an index "IDX" in global clock order.
rng = np.random.default_rng(18)
stamps, names = 2_000, [f"s{i:02d}" for i in range(20)]
index = rng.normal(0, 0.01, stamps)
index_before = np.concatenate([[0.0], index[:-1]])
beta = np.linspace(0.5, 1.5, len(names))
stocks = beta * index[:, None] + 0.4 * index_before[:, None] + rng.normal(0, 0.01, (stamps, len(names)))
pl.DataFrame({
    "t": np.repeat(np.arange(stamps), len(names) + 1),
    "symbol": np.tile(names + ["IDX"], stamps),
    "r": np.column_stack([stocks, index]).ravel(),
}).write_parquet("panel.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1 to 5. Compute cross-sectional residual, z-score, rank, and spread vs. "IDX".
clock = dict(clock="t", gap_cap=1, group="symbol")
is_stock = pl.when(pl.col("symbol") != "IDX").then(1.0).otherwise(0.0)
out = pl.scan_parquet("panel.parquet").rheon.with_windows(
    resid=pl.col("r") - rp.ops.cross_mean("r", weight=is_stock),
    z=(pl.col("r") - rp.ops.cross_mean("r", weight=is_stock)) / rp.ops.cross_std("r", weight=is_stock),
    rank=rp.ops.cross_rank("r"),
    excess=pl.col("r") - rp.ops.cross_ref("r", where=pl.col("symbol") == "IDX"),
    **clock,
).collect()
print(out.filter(pl.col("t") == 1999, pl.col("symbol").is_in(["s00", "s19", "IDX"])))
```

```text
shape: (3, 7)
┌──────┬────────┬───────────┬───────────┬───────────┬──────┬───────────┐
│ t    ┆ symbol ┆ r         ┆ resid     ┆ z         ┆ rank ┆ excess    │
│ ---  ┆ ---    ┆ ---       ┆ ---       ┆ ---       ┆ ---  ┆ ---       │
│ i64  ┆ str    ┆ f64       ┆ f64       ┆ f64       ┆ f64  ┆ f64       │
╞══════╪════════╪═══════════╪═══════════╪═══════════╪══════╪═══════════╡
│ 1999 ┆ s00    ┆ 0.002546  ┆ 0.0073    ┆ 0.748418  ┆ 16.0 ┆ 0.004484  │
│ 1999 ┆ s19    ┆ -0.021623 ┆ -0.016868 ┆ -1.729279 ┆ 2.0  ┆ -0.019685 │
│ 1999 ┆ IDX    ┆ -0.001938 ┆ 0.002817  ┆ 0.288772  ┆ 12.0 ┆ 0.0       │
└──────┴────────┴───────────┴───────────┴───────────┴──────┴───────────┘
```

Because `cross_rank` takes no weight, it ranks `"IDX"` alongside all 20 stocks. Every value matches Polars' in-memory window expression (such as `pl.col("r").mean().over("t")`) while streaming in bounded memory.

## Make a feature known when the row arrives

**Pass `closed="left"` whenever a cross-sectional column will feed a predictive model.** A row's own timestamp contains the row's own return plus simultaneous peers that are unknown until the timestamp closes. Under `closed="left"`, every row reads the *previous* timestamp's cross-section—strictly known on arrival.

1. **Pass `closed="left"` on the cross operator.** It returns null on the stream's opening timestamp and on the first timestamp after any gap exceeding `gap_cap`.
2. **Pass the resulting column in `features`** and fit per group using the matching `group=` column.

This recipe compares out-of-sample variance explained using `closed="left"` (`mean_before`) versus leaking the contemporaneous cross-section (`mean_now`):

```python
# 1. Build causal (previous-stamp) vs. contemporaneous cross-sectional mean return.
features = pl.scan_parquet("panel.parquet").filter(pl.col("symbol") != "IDX").rheon.with_windows(
    mean_before=rp.ops.cross_mean("r", closed="left"),
    mean_now=rp.ops.cross_mean("r"),
    **clock,
)
# 2. Fit one per-stock ridge model on each feature.
fit = dict(targets=["r"], half_life=float("inf"), group="symbol")
specs = [
    rp.spec.ewridge("before", features=["mean_before"], **fit),
    rp.spec.ewridge("now", features=["mean_now"], **fit),
]
out = features.rheon.fit_predict(specs).collect()

# Measure fraction of return variance explained over the second half of the stream.
late = out.filter(pl.col("t") >= 1000)
for s in ("before", "now"):
    explained = 1 - (late[s].struct.field("resid_r") ** 2).mean() / (late["r"] ** 2).mean()
    print(f"{s}: {explained:.3f}")
```

```text
before: 0.061
now: 0.573
```

The causal lagged cross-section (`before`) legitimately captures `6%` (`0.061`) of return variance from the `0.4` lagged index loading. The contemporaneous `now` feature jumps to `57%` (`0.573`) purely by leaking simultaneous returns unavailable at prediction time.

## Key parameters

Control timestamp causality, peer weighting, peer subsets, and per-stamp memory on `rp.ops.cross_*` operators with these parameters:

| parameter | default | effect |
|---|---|---|
| `closed` | `"right"` | `"right"` reads the current timestamp (for descriptive spreads); `"left"` reads the previous timestamp so predictive features stay strictly causal; `cross_rank` then ranks the row in its group's place among the other groups' values there, so ranks run from 1 to the groups. |
| `weight` | `None` (unit weight) | Column or element-wise expression weighting each row in `cross_mean`, `cross_std`, or `cross_quantile` (`0` excludes a row from the aggregate while still emitting to it). |
| `where` (`cross_ref`) | required | Boolean predicate selecting the single reference group at each timestamp whose value is broadcast across all rows. |
| `carry` | `False` | `True` reads each group's latest row at (`"right"`) or before (`"left"`) the timestamp, so a group with no row there still counts with its last value; a null value or a weight of `0` in a group's latest row takes the group out. Not with `neighbors`. |
| `max_age` | `None` (until `gap_cap`) | With `carry=True`, the age at which a carried value leaves: clock units, or a duration such as `"5m"`. |
| `neighbors` | `None` (all groups) | List column naming each row's allowed peer group keys (for example, a stock's sector) to restrict the cross-section. |
| `max_state_bytes` | `262144` (256 KiB) | Per-operator memory cap on buffered rows of an open `"right"` stamp (at most `max_total_bytes`). |
| `group` (`.rheon.with_windows`) | `None` | Identifies each entity in the cross-section; required whenever a query includes any `cross_*` operator. |

## Check the result

**Validate any cross operator on a small sample against Polars' `.over(clock)`** (such as `pl.col("r").rank().over("t")` versus `cross_rank`). Both agree.

| what you see | what it means | what to do |
|---|---|---|
| step-back error naming a row behind the currently open stamp | rows are not globally sorted by `clock` across groups | sort by `(clock, group)` before `.rheon.with_windows`, or pass `on_step_back="skip"` to drop late rows |
| all-null cross-sectional column | fewer than two weighted non-null rows share each timestamp | verify groups share aligned timestamps (round or bucket timestamps onto a common grid first) |
| error reporting multiple reference rows at one stamp | `where` matched more than one row at a single timestamp | tighten the `where` predicate to select exactly one group |
| warning that open stamp state passed half of `max_state_bytes` | `closed="right"` buffers all rows of the active timestamp until it closes | increase `max_state_bytes`, or switch to `closed="left"` where mean and std hold no row buffer |
| unrealistically high predictive accuracy | feature used default `closed="right"` and leaked contemporaneous values | pass `closed="left"` on every predictive cross-sectional feature |

For per-group time windows instead of same-stamp peers, see [Make features that look back over the stream](make-window-features.md). To pool regression slopes across sparse groups, use `prior_from` in [Shrink each group's fit toward a parent](shrink-each-groups-fit-toward-a-parent.md).

## Next steps

Extend this workflow with these related guides and references:

- [Across groups at one stamp](../WINDOWS.md#across-groups-at-one-stamp) — full semantics for `closed`, `neighbors`, `weight`, and tie handling.
- [Make features that look back over the stream](make-window-features.md) — combine cross-sectional and rolling time-window operators in one pass.
- [Put rows in clock order](put-rows-in-clock-order.md) — enforce global `(clock, group)` ordering across partitioned Parquet files.
- [Build a streaming multi-asset panel pipeline](../tutorials/multi-asset-panel-pipeline.md) — end-to-end tutorial combining `cross_mean(..., closed="left")` with hierarchical modeling.
