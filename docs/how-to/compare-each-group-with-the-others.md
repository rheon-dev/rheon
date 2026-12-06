<!-- kind: how-to -->
# Compare each group with the others

This how-to is for anyone whose stream holds many groups at each instant,
such as the returns of many stocks at each timestamp, who wants each row
read against the others at the same instant. It makes a stock's return
less the mean of every stock's, its z-score and its rank, and its return
beside an index's, with the cross operators of `rp.ops`. It also makes a
feature from the instant before, which is known when the row arrives.

## Prerequisites

These steps need the library and a stream of groups:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- A [clock](../GLOSSARY.md#time) column and a group column, the rows in
  clock order across all groups, so that the rows of one instant arrive
  together. [Put rows in clock order](put-rows-in-clock-order.md) shows
  how to sort them.
- [Make features that look back over the stream](make-window-features.md),
  which shows how `.rheon.with_windows` computes the operators as columns.

## Read each row against its instant

A cross operator reduces the rows of every group at one clock value, a
stamp, and gives the result to each row of that stamp. By default a row
reads its own stamp, so its value comes out once the stamp's last row has
arrived, when the next stamp starts or the input ends.

1. **Compute the operators with `.rheon.with_windows`, giving `clock`,
   `gap_cap` and `group`.** `rp.ops.cross_mean`, `cross_std`, `cross_rank`
   and `cross_quantile` each read one column of the stamp's rows.
2. **Write the comparison as Polars arithmetic around them**, such as
   `pl.col("r") - rp.ops.cross_mean("r")` for a cross-sectional residual,
   what a stock did beyond what every stock did.
3. **Use `cross_quantile("r", 0.5)` in place of the mean when one group's
   outlier should not move the level.**
4. **Give `weight` an expression that is 0 on rows to leave out of the
   cross-section,** such as an index among the stocks. Those rows still
   read the result.
5. **Read one group's value on every row with `rp.ops.cross_ref` and a
   `where` predicate** that picks that group's row, such as the index.

This code builds 2,000 timestamps of 20 stocks and an index. Each stock
moves with the index by its own beta, and also with the index's return
one timestamp before:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 2,000 timestamps of 20 stocks and an index "IDX", in clock order.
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

# 1 to 5. Each row against the stocks at its own timestamp, and against the index.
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

The rank takes no weight, so it ranks the index among the stocks. Each
value is the one Polars gives over the clock on the whole frame, such as
`pl.col("r").mean().over("t")`, while the stream arrives in chunks.

## Make a feature known when the row arrives

A row's own stamp holds the row's own value and those of rows that arrive
at the same instant. A model that predicts a row from its own stamp's
cross-section reads what was not known when the row arrived. Under
`closed="left"` a row reads the stamp before its own, so its value is
known as the row arrives.

1. **Give the operator `closed="left"`.** It is null on the first stamp,
   which has no stamp before it, and on the first stamp after a gap past
   `gap_cap`.
2. **Name the column in the model's `features`, and fit with the same
   `group`.**

This code fits each stock's return on the mean of every stock's return at
the stamp before, and, for comparison, on the mean at its own stamp:

```python
# 1. The stocks' mean return at the stamp before, and at the row's own stamp.
features = pl.scan_parquet("panel.parquet").filter(pl.col("symbol") != "IDX").rheon.with_windows(
    mean_before=rp.ops.cross_mean("r", closed="left"),
    mean_now=rp.ops.cross_mean("r"),
    **clock,
)
# 2. A ridge on each, a fit for each stock.
fit = dict(targets=["r"], half_life=float("inf"), group="symbol")
specs = [
    rp.spec.ewridge("before", features=["mean_before"], **fit),
    rp.spec.ewridge("now", features=["mean_now"], **fit),
]
out = features.rheon.fit_predict(specs).collect()

# The share of the return's variance each predicts, over the second half.
late = out.filter(pl.col("t") >= 1000)
for s in ("before", "now"):
    explained = 1 - (late[s].struct.field("resid_r") ** 2).mean() / (late["r"] ** 2).mean()
    print(f"{s}: {explained:.3f}")
```

```text
before: 0.061
now: 0.573
```

Each stock follows the index's last return by 0.4, and the mean of the
stamp before, which moves with that return, predicts 6% of the variance. The fit on the
row's own stamp predicts 57%, but no live model could read that column in
time.

## Check the result

**Compare a column with Polars' `over` the clock on the whole frame,**
such as `pl.col("r").rank().over("t")` against `cross_rank`, on a sample
small enough to load. The two agree.

| what you see | what it means | what to do |
|---|---|---|
| an error naming a row whose stamp comes before the one already open | the rows are not in clock order across groups | sort the stream by the clock, then the group |
| a column null on every row | each stamp holds fewer than two rows of weight with a value, and one row is no cross-section | check that the groups share clock values; round each clock to a common grid first |
| an error that `where` picks a second row at a stamp | two rows of one stamp match the reference predicate | make the predicate pick one group |
| a warning that a stamp took the state past half of `max_state_bytes` | under `closed="right"` a stamp's rows are held until it closes | give a larger `max_state_bytes`; under `closed="left"` a mean or a spread holds no row |
| a model on a cross-sectional feature that looks too good | the feature reads the row's own stamp | give the operator `closed="left"` |

`neighbors=` reads only the groups a list column names, such as a stock's
sector. [Across groups at one stamp](../WINDOWS.md#across-groups-at-one-stamp)
explains the stamps and the state, and every parameter is in the
docstrings of
[`cross_mean`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.cross_mean),
[`cross_std`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.cross_std),
[`cross_rank`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.cross_rank),
[`cross_quantile`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.cross_quantile)
and
[`cross_ref`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.cross_ref).
