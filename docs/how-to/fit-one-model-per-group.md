<!-- kind: how-to -->
# Fit one model per group

Fit an independent model for every distinct value of a column—such as one model per stock or per hour of the day—in a single streaming pass.

A [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) maintains one model per [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) and per [group](../GLOSSARY.md#the-model-bank-and-what-it-reads), split by the column named in `group=`. Each group learns only from its own rows on its own [clock](../GLOSSARY.md#time), producing the exact same predictions as running the spec on that group's rows in isolation.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The examples use `df` (400 rows cycling across four stocks `b0` to `b3` in `stock_id`) and `lf` (a [query](../GLOSSARY.md#the-model-bank-and-what-it-reads) over the same rows in `ticks.parquet`).
- A grouping column already in the stream or derived in your Polars query. Group columns may be integer, float, text, boolean, or temporal types.

## Fit a model for each value of a column

Set `group=` on the spec so the bank maintains an isolated model for every unique key in one pass.

1. **Pass the grouping column to `group=`**, such as `group="stock_id"`.
2. **Run the bank as usual** with `fit_predict`, `fit`, or a query's `rheon.fit_predict`. Each row is predicted and learned by its own group's model.
3. **Inspect active groups with `bank.groups()`**, which reports each group key, the count of rows fed, and its last clock value.

This example fits one ridge model per stock using `df` from [Example data](../EXAMPLE-DATA.md):

```python
# 1. Configure one ridge model per stock_id.
per_stock = rp.spec.ewridge(
    "per_stock", targets=["y"], features=["x0", "x1"], clock="t", half_life=600.0, gap_cap=300.0,
    group="stock_id",           # maintain an independent model for each stock
)
# 2. Fit all stocks together in a single pass.
bank = rp.ModelBank([per_stock])
together = bank.fit_predict(df)
# 3. Inspect active groups, row counts, and last clock values.
for row in bank.groups().iter_rows(named=True):
    print(f"group {row['group']}: {row['rows_fed']} rows, the last at t = {row['clock_last']}")
```

```text
group b0: 100 rows, the last at t = 396.0
group b1: 100 rows, the last at t = 397.0
group b2: 100 rows, the last at t = 398.0
group b3: 100 rows, the last at t = 399.0
```

## Group on a column made in the query

**When the grouping key does not exist in the raw stream, derive it with Polars' `with_columns` before the bank and pass that column to `group=`.** While `holt` supports built-in additive or multiplicative seasonality (`seasonal="add"` or `"mul"`), grouping it on a derived phase column is a flexible alternative. Giving `group="hour"` fits an independent level and trend for every hour of the day (see [Forecast a seasonal series](forecast-a-seasonal-series.md) for built-in seasonal models).

1. **Create the derived column with `with_columns`**, such as `hour=pl.col("ts").dt.hour()`.
2. **Name that column in `group=`**, such as `group="hour"`.
3. **Execute the query** with `collect` (or `sink_parquet` for larger-than-memory streams).

This example uses `lf` from [Example data](../EXAMPLE-DATA.md):

```python
seasonal = rp.spec.holt("seasonal", targets=["y"], clock="ts", gap_cap="1h",
                        half_life="2h", group="hour")         # 2. independent level and trend per hour
by_hour = lf.with_columns(hour=pl.col("ts").dt.hour()).rheon.fit_predict([seasonal]).collect()   # 1 & 3: derive hour and run
# Summarize row counts and final predictions for each hour's model.
per_hour = by_hour.group_by("hour", maintain_order=True).agg(
    rows=pl.len(), last_pred=pl.col("seasonal").struct.field("pred_y").last())
for row in per_hour.iter_rows(named=True):
    print(f"hour {row['hour']}: {row['rows']} rows, last prediction {row['last_pred']:.3f}")
```

```text
hour 9: 30 rows, last prediction 0.696
hour 10: 60 rows, last prediction 1.576
hour 11: 60 rows, last prediction 0.783
hour 12: 60 rows, last prediction 0.948
hour 13: 60 rows, last prediction 0.480
hour 14: 60 rows, last prediction 0.724
hour 15: 60 rows, last prediction 0.466
hour 16: 10 rows, last prediction 3.179
```

## Key parameters

Control per-group isolation, automatic group closing, and bank memory limits with these six parameters and methods:

| parameter | default | effect |
|---|---|---|
| `group` (spec) | `None` | Column name whose distinct values each receive an independent model state and clock. |
| `group_close` (spec) | `None` | Automatic eviction mode: `"monotone"` closes earlier keys as keys rise, and `"session"` closes groups when `session` changes. |
| `session`, `session_gap` (spec) | `None` | Session identifier column and clock step (or `"reset"`) applied per group at session boundaries. |
| `closed_groups` (`fit_predict` / `fit`) | `None` | Output Parquet path for draining `group_close` summary rows after each chunk instead of buffering them in RAM. |
| `max_total_bytes` (`ModelBank` / `fit_predict`) | `None` | Total open-group byte ceiling across the bank; warns at 512 MiB and 1 GiB when unset. |
| `bank.drop_groups(keys)`, `bank.drop_groups(before=cutoff)` | manual | Evict inactive group keys in a Python loop, or every group whose last clock is before `cutoff` in one call, freeing their model state and refit reservations. |

## Check that it worked

**Verify isolation by running the same spec without `group` on a single group's filtered rows.** The predictions should match to `0.0`. This check uses `df` from [Example data](../EXAMPLE-DATA.md) along with `per_stock` and `together` from [Fit a model for each value of a column](#fit-a-model-for-each-value-of-a-column):

```python
# Compare stock b0 inside the grouped bank against an ungrouped fit on b0 alone.
alone = {**per_stock, "group": None}           # specs are plain dicts: remove grouping
b0 = rp.ModelBank([alone]).fit_predict(df.filter(pl.col("stock_id") == "b0"))
in_bank = together.filter(pl.col("stock_id") == "b0")["per_stock"].struct.field("pred_y")
print(f"b0 in the bank against b0 alone: {(in_bank - b0['per_stock'].struct.field('pred_y')).abs().max()} largest difference")
```

```text
b0 in the bank against b0 alone: 0.0 largest difference
```

| what you see | what it means | what to do |
|---|---|---|
| type-family refusal on a later chunk or file | the `group` column changed type family (such as `Int64` to `Float64`) | cast the `group` column to one consistent dtype before the bank |
| bank memory climbs steadily across long runs | new group keys keep arriving without eviction | enable `group_close="monotone"` / `"session"`, call `bank.drop_groups(...)`, or cap `max_total_bytes` |
| grouped predictions differ from an isolated single-group fit | rows within the group arrived in a different order or stepped back | sort the input by clock with `maintain_order=True` before the bank |
| small groups produce noisy slopes | every group fits independently with zero pooling | shrink group fits toward a pooled parent spec ([Shrink each group's fit toward a parent](shrink-each-groups-fit-toward-a-parent.md)) |

When sparse groups benefit from pooling rather than strict isolation, link each group to a shared parent spec ([Shrink each group's fit toward a parent](shrink-each-groups-fit-toward-a-parent.md)). When you want cross-sectional features across groups at each timestamp, compute them with `rp.ops.cross_*` ([Compare each group with the others](compare-each-group-with-the-others.md)).

## Keep the group column's type

**Keep each `group` or `session` column within one type family across all chunks and files.** Cast mismatched files upfront with Polars' `cast` before passing them to the bank. Because group keys are formatted as text, an `Int64` `1` and a `Float64` `1.0` would become distinct groups. The bank records the type family from its first chunk—integer, float, text, boolean, or temporal (including unit and time zone)—in its saved state and refuses mismatched types by name. Compatible widths within a family (such as `Int32` after `Int64`, or `Categorical` after `String`) are accepted. Readers such as `bank.groups()` return keys as text, sorted numerically for integer columns with any null group listed first.

## Bound the memory of many groups

**By default, a model bank retains every group it has seen.** For long-running streams with unbounded keys, choose one of three ways to cap memory:

- **Evict inactive keys manually** in a Python loop by listing quiet keys with `bank.groups()` and removing them with `bank.drop_groups(...)`, or in one call with `bank.drop_groups(before=cutoff)` ([Drop the groups that have gone quiet](run-a-bank-in-a-python-loop.md#drop-the-groups-that-have-gone-quiet)). Dropping a group frees its state and any refit memory reservation it held.
- **Close completed groups automatically** with `group_close`, which writes each [closed group](../GLOSSARY.md#saving-and-serving)'s running sums out and frees its state. Use `group_close="monotone"` for keys arriving in strictly rising order (such as block IDs, with dates cast to integers or text first), or `group_close="session"` to close each group when its `session` column changes. Drain closed rows with `bank.closed_groups()`, or write them directly to disk with `closed_groups=` so they do not pile up in memory ([Close groups and read each one's row](close-groups.md)).
- **Enforce a total bank memory ceiling** with `ModelBank(max_total_bytes=...)`, which tracks grown per-group state across the bank ([Bound memory](bound-memory.md)).

## Next steps

Extend this workflow with related guides and references:

- [Close groups and read each one's row](close-groups.md) — drain closed-group running sums automatically with `group_close` and `closed_groups=`.
- [Shrink each group's fit toward a parent](shrink-each-groups-fit-toward-a-parent.md) — borrow strength across groups with hierarchical `prior_from` shrinkage.
- [Bound a run's memory](bound-memory.md) — cap total open-group state with `max_total_bytes` and control Polars read-ahead.
- [Use more cores](use-more-cores.md) — parallelize grouped specs automatically across CPU threads.
