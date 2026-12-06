<!-- kind: how-to -->
# Track a column's quantiles

This how-to is for anyone who watches a column's percentiles as it
streams, such as a latency's 99th, a return's 1st or a spread's median,
with the mean of the tail past each one. It keeps a sketch of the column
in bounded memory with `tdigest` or `ddsketch`, assumes no distribution,
and reads each row's quantiles from the rows before it.

## Prerequisites

These steps need the library and a column to sketch:

- rheon installed with Polars, and numpy for the recipe, which builds its
  own data and saves it to a parquet file.
- A numeric column in [clock](../GLOSSARY.md#time) order. For one sketch
  per series, give the spec a `group` column, as [Fit one model per
  group](fit-one-model-per-group.md) shows.
- The parameters of
  [`rp.spec.tdigest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.tdigest)
  and
  [`rp.spec.ddsketch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ddsketch),
  which their docstrings define.

## Choose the sketch

The two sketches differ in how their error is measured and in whether
they forget:

| sketch | its error | forgets | use it for |
|---|---|---|---|
| `tdigest` | uniform in rank: at most about 0.002 of the rows at the default `compression` | never | values near 0 or of both signs: returns, residuals, spreads |
| `ddsketch` | relative to the value: within 0.78% of it at the default `relative_accuracy` | by `window_rows`, `window_size` or `half_life`, or never | values above 0 whose scale matters: latencies, sizes, prices, losses |

For a column's skew and kurtosis rather than its quantiles, see `ewm_moments`
in [Measure heavy tails](measure-heavy-tails.md#track-a-columns-skew-and-kurtosis).
For quantiles read from a fitted family, see [Fit a distribution to a
target](fit-a-distribution-to-a-target.md).

## Track the quantiles of every row so far

`tdigest` keeps every row it has learned, merged into centroids whose
number its `compression` bounds.

1. **Name the column in `targets`, and list the levels in `quantiles`.**
   Each level writes two fields: `q<level>_<t>`, the quantile, and
   `es<level>_<t>`, the mean of the rows past it. A level below 0.5 reads
   the lower tail, and one at or above it the upper.
2. **Give a larger `compression` for a tighter quantile.** 200 halves the rank
   error of the default 100, for twice the state. A level nearer 0 or 1
   than the compression resolves is refused, with the compression that
   would resolve it named.
3. **Run the query.** A level is null, `level_beyond_sample`, until the
   rows identify it: 0.05 and 0.95 from the twentieth row, 0.01 and 0.99
   from the hundredth.

This code sketches 100,000 returns of Student's t with 3 degrees of
freedom and reads the 1% and 99% levels:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 100,000 returns of Student's t at 3 degrees of freedom: both signs, heavy tails.
rng = np.random.default_rng(21)
ret = rng.standard_t(3, 100_000)
pl.DataFrame({"ret": ret}).write_parquet("returns.parquet")

# 1 to 3. A t-digest of the returns at the 1% and 99% levels.
spec = rp.spec.tdigest("tails", targets=["ret"], quantiles=[0.01, 0.99])
out = pl.scan_parquet("returns.parquet").rheon.fit_predict([spec]).collect()
tails = out["tails"].struct.unnest()
print(tails["withheld_reason"].value_counts().sort("count"))

# The last row's reading, from the 99,999 rows before it, beside the exact values of those rows.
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

The levels were null on the first 99 rows, too few to reach 1%. At the
last row the sketch's 1% quantile has 0.97% of the rows below it, an
error of 0.0003 in rank, and each tail's mean is within 2% of the exact
one. Its state is at most 101 centroids and a buffer of 800 rows,
whatever the stream's length.

## Track quantiles that follow a change

`ddsketch` drops each row as it leaves a window, exactly, so its reading
is the sketch of the window's rows alone.

1. **Use `ddsketch`, and give it a window or a decay.** `window_rows=5_000`
   reads the last 5,000 rows alone, exactly. `window_size` reads the rows
   of the last span of the clock, and `half_life` weighs older rows less.
2. **Give `relative_accuracy` for a tighter reading,** such as `0.001`.
   Halving it doubles the buckets a range of values takes.
3. **Run the query.** Each row reads its levels from the window before it.

This code sketches 60,000 latencies whose level doubles at row 40,000,
with a window of 5,000 rows and with no window:

```python
# 60,000 lognormal latencies in milliseconds, twice as slow from row 40,000.
lat = rng.lognormal(3.0, 0.5, 60_000) * np.where(np.arange(60_000) < 40_000, 1.0, 2.0)
pl.DataFrame({"latency_ms": lat}).write_parquet("latency.parquet")

# 1 to 3. The 99th percentile over the last 5,000 rows, and over every row.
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

The sketch over the window is within 0.6% of the exact quantile of its 5,000
rows on each row, inside its accuracy of 0.78%. It reached the new level
once the window had turned over. The sketch of every row still reads 92.1
at row 50,000, where a fifth of its rows are from after the change.

## Check the result

**Hold a row's reading against the exact quantile of the same rows,** as
both recipes do with numpy, on a stretch you can keep in memory. The
t-digest's quantile should be within about 0.002 of the rows in rank, and
the DDSketch's within its `relative_accuracy` of the value.

| what you see | what it means | what to do |
|---|---|---|
| `withheld_reason` `level_beyond_sample` | the rows do not yet reach that level | wait; a level `p` needs about `1/p` rows |
| `level_collapsed` on a `ddsketch` | the sketch reached `max_state_bytes` and merged its smallest buckets | give a larger `max_state_bytes`, or a larger `relative_accuracy` |
| a `tdigest` quantile that lags a change | the digest never forgets | use `ddsketch` with a window or `half_life` |
| an error that `half_life` is refused | `tdigest` keeps every row | leave it out, or use `ddsketch` |

Each field is in [OUTPUTS.md](../OUTPUTS.md#tdigest), and
[`ddsketch`'s](../OUTPUTS.md#ddsketch) beside it.
