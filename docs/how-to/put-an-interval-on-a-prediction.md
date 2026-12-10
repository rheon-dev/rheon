<!-- kind: how-to -->
# Put an interval on a prediction

This how-to is for anyone who serves a model's predictions and wants an
interval beside each one that covers the target as often as asked. It
builds a Gaussian interval from the residuals' spread, an interval from a
quantile of their size, and a conformal interval that holds its coverage whatever
the residuals do, including when targets arrive late. It also puts
several levels or an uneven interval on each row, and a p-value on each
row's error.

## Prerequisites

These steps need the library and a model whose error to measure:

- rheon installed with Polars, and numpy to make the examples' data.
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) of one of the
  linear models, such as `ewridge`, which take `emit_sigma`,
  `resid_quantiles`, `conformal` and `emit_conformal_p`. [What each costs, and which models
  take it](../DIAGNOSTICS.md#what-each-costs-and-which-models-take-it)
  lists them.

## Put an interval on each prediction

Each interval is read before its row, from the model's
[out-of-sample](../explanation/out-of-sample.md) residuals, so it can be
served with the row's prediction. [How wide is its
error?](../DIAGNOSTICS.md#how-wide-is-its-error) defines each field and
what it assumes.

1. **Turn on the intervals in the spec.** `emit_sigma=True` adds
   `sigma_<t>`, the residuals' spread. `resid_quantiles=[0.9]` adds
   `abs_resid_q0.9_<t>`, a quantile of `|resid|`. `conformal=0.9` adds
   `lo_<t>` and `hi_<t>`, an interval tracked to cover 90% of the rows,
   and `coverage_<t>`, the coverage it has delivered.
2. **Run the query.**
3. **Drop its first several half-lives of rows with `.slice(n)`,** while
   `sigma`, the quantile and the conformal interval's multiplier of
   `sigma` approach their steady values. For example, drop ten
   half-lives with `.slice(5_000)` at a half-life of 500 rows.
4. **Build each interval:** `pred ± 1.645 · sigma` for a Gaussian 90%
   interval, `pred ± abs_resid_q0.9` from the quantile, or `lo` to `hi`.
5. **Read each interval's share of rows covered and its mean
   half-width.**

This code builds three 90% intervals on two streams of the same relation,
one with Gaussian noise and one with Student's t at 3 degrees of freedom,
scaled to the same standard deviation:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# The same relation twice, once with Gaussian noise and once with Student's t at 3 degrees of
# freedom scaled to the same standard deviation.
rng = np.random.default_rng(11)
n = 50_000
x0, x1 = rng.standard_normal((2, n))
noise = {"gauss": rng.standard_normal(n), "t3": rng.standard_t(3, n) / np.sqrt(3.0)}
pl.DataFrame({"x0": x0, "x1": x1} | {f"y_{k}": 1.0 * x0 + 0.5 * x1 + v for k, v in noise.items()}).write_parquet("width.parquet")
streams = pl.scan_parquet("width.parquet")

# 1. One ridge per stream, with each of the three intervals.
specs = [
    rp.spec.ewridge(
        k, targets=[f"y_{k}"], features=["x0", "x1"], half_life=500.0,
        emit_sigma=True,  # sigma: for the Gaussian interval pred ± 1.645 sigma
        resid_quantiles=[0.9],  # abs_resid_q0.9: the exponentially weighted 90% quantile of |resid|
        conformal=0.9,  # lo, hi: an interval tracked to cover 90% of the rows
    )
    for k in noise
]
# 2 and 3. Run the query, past its first ten half-lives.
out = streams.rheon.fit_predict(specs).slice(5_000).collect()

# 4 and 5. Each interval's share of rows covered, and its mean half-width.
print(f"{'noise':6} {'interval':>20} {'covered':>8} {'half-width':>11}")
for k in noise:
    rows = out.select(pl.col(k).struct.unnest(), y=pl.col(f"y_{k}"))
    miss = (pl.col("y") - pl.col(f"pred_y_{k}")).abs()
    intervals = {
        "pred ± 1.645 sigma": 1.645 * pl.col(f"sigma_y_{k}"),
        "pred ± q0.9": pl.col(f"abs_resid_q0.9_y_{k}"),
        "conformal": (pl.col(f"hi_y_{k}") - pl.col(f"lo_y_{k}")) / 2,
    }
    for name, half in intervals.items():
        covered, width = rows.select(covered=(miss <= half).mean(), width=half.mean()).row(0)
        print(f"{k:6} {name:>20} {covered:>8.3f} {width:>11.3f}")
```

```text
noise              interval  covered  half-width
gauss    pred ± 1.645 sigma    0.899       1.642
gauss           pred ± q0.9    0.900       1.647
gauss             conformal    0.900       1.654
t3       pred ± 1.645 sigma    0.928       1.585
t3              pred ± q0.9    0.900       1.359
t3                conformal    0.900       1.374
```

On Gaussian noise the three intervals are the same: each covers 90% of the
rows at the same width. On Student's t, the Gaussian interval covers 92.8%,
more than asked, because `sigma` is inflated by the rare huge residuals,
and it is wider than it needs to be for most rows. The quantile and the
conformal interval cover 90.0% at a half-width of 1.36 and 1.37, against
the Gaussian interval's 1.59. Three more streams of 200,000 rows, with a
half-life of 2,000 rows, were measured on 2026-11-08. On Student's t
noise at 2.5 degrees of freedom the Gaussian interval covered 95.1%, and
on a scale mixture 94.2%. The third stream's slope flips halfway and its
noise triples at three quarters. On it the Gaussian interval covered
90.0% overall, since its 91.5% while the slope is relearned and its
88.3% after the noise triples cancel out. `conformal` covered 90.0% on
all three.

**Serve `lo` and `hi` from `conformal` when the coverage must hold, and
`sigma` when a scale is enough.** `conformal` tracks a quantile of
`|resid| / sigma`, a multiplier `m`, and serves `pred ± m · sigma`, so its
long-run coverage is the number asked for, whatever the residuals do, and
the interval moves with `sigma` between steps.

## Score a conformal interval in one call

`rp.eval.interval_metrics(out, spec)` scores a spec's `conformal`
intervals from its output column, so the coverage and width of step 5 need
no expressions of your own. Pass the spec dict, so the call reads the
nominal coverage from it.

1. **Call `rp.eval.interval_metrics(out, spec)`** on the output of
   [Put an interval on each prediction](#put-an-interval-on-each-prediction),
   past its first rows.
2. **Read `coverage` against `nominal_coverage`.** `mean_width` is the
   interval's mean width, `lo` to `hi`. `winkler` is Winkler's interval
   score, the width plus `2 / (1 − coverage)` times each miss's distance
   outside the interval: lower is better. `ssc` is the lowest coverage
   among `ssc_bins` (3 by default) equal groups of rows sorted by width.
   An `ssc` well below `coverage` says the narrow intervals miss more often
   than the wide ones.
3. **Give `window_rows=` to score each run of that many rows apart,** or
   `group=` to score each group.

This code reads `out` and `specs` from the first example:

```python
# The conformal intervals of both streams, scored.
for spec in specs:
    row = rp.eval.interval_metrics(out, spec).row(0, named=True)
    print(f"{spec['name']:6} coverage {row['coverage']:.3f} of {row['nominal_coverage']}, "
          f"mean width {row['mean_width']:.2f}, winkler {row['winkler']:.2f}, ssc {row['ssc']:.3f}")
```

```text
gauss  coverage 0.900 of 0.9, mean width 3.31, winkler 4.14, ssc 0.874
t3     coverage 0.900 of 0.9, mean width 2.75, winkler 4.46, ssc 0.880
```

The Student's t interval is narrower and covers as often, but its misses
lie farther out, so its Winkler score is the higher of the two.

## Put several levels, or an uneven interval, on each row

A list of levels gives one conformal interval at each, tracked apart, so
a row can be served at 80% and at 95% at once. The bounds are sorted as
they are read, so a wider level's interval always holds a narrower one's.
On skewed residuals a symmetric interval misses mostly on one side.
`conformal_symmetric=False` tracks the lower and the upper bound apart,
each to miss on half of the share asked, so the interval moves toward
the long tail.

1. **Give `conformal` a sorted list of levels,** such as `[0.8, 0.95]`.
   Each row gains `lo_c<lvl>_<t>`, `hi_c<lvl>_<t>` and
   `coverage_c<lvl>_<t>` for each level, such as `lo_c0.8_y`, in place
   of `lo_<t>`, `hi_<t>` and `coverage_<t>`.
2. **Set `conformal_symmetric=False`** for residuals that are skewed.
3. **Run the query, and read each level's share of rows below `lo` and
   above `hi`.** An even interval at 90% misses on 5% of the rows each
   side.

This code puts 80% and 95% intervals on a stream whose noise is skewed to
the right, an exponential less its mean, once even and once uneven:

```python
# y = 1.0 x0 + 0.5 x1 + noise skewed to the right: an exponential less its mean.
rng = np.random.default_rng(13)
n = 50_000
x0, x1 = rng.standard_normal((2, n))
pl.DataFrame({"x0": x0, "x1": x1, "y": 1.0 * x0 + 0.5 * x1 + rng.exponential(1.0, n) - 1.0}).write_parquet("skew.parquet")

# 1 and 2. Two levels on each row, with the bounds tracked together or apart.
common = dict(targets=["y"], features=["x0", "x1"], half_life=500.0, conformal=[0.8, 0.95])
levels = [
    rp.spec.ewridge("even", **common),
    rp.spec.ewridge("uneven", conformal_symmetric=False, **common),  # each bound tracked on its own side
]
out = pl.scan_parquet("skew.parquet").rheon.fit_predict(levels).slice(5_000).collect()

# 3. Each level's share of rows below lo and above hi, and its mean width.
print(f"{'spec':7} {'level':>5} {'below lo':>9} {'above hi':>9} {'width':>6}")
for spec in levels:
    rows = out.select("y", pl.col(spec["name"]).struct.unnest())
    for level in ["0.8", "0.95"]:
        lo, hi = pl.col(f"lo_c{level}_y"), pl.col(f"hi_c{level}_y")
        below, above, width = rows.select(
            below=(pl.col("y") < lo).mean(), above=(pl.col("y") > hi).mean(), width=(hi - lo).mean()
        ).row(0)
        print(f"{spec['name']:7} {level:>5} {below:>9.3f} {above:>9.3f} {width:>6.2f}")
```

```text
spec    level  below lo  above hi  width
even      0.8     0.059     0.141   1.90
even     0.95     0.000     0.050   4.07
uneven    0.8     0.100     0.100   2.20
uneven   0.95     0.025     0.025   3.71
```

Both forms cover each level's share of the rows, 80% and 95%. The even
interval misses 14.1% of the rows above at 80%, and at 95% it misses
5.0% above and almost none below. The uneven one misses on 10% each side at 80%, and 2.5% at 95%.
At 95% it is also the narrower, 3.71 wide against 4.07, since its lower
bound no longer reaches as far down as the upper reaches up.

## Give each row's error a p-value

An interval says whether a row's error was unusual at one level. A
conformal p-value says how unusual: the weighted share of earlier rows
whose `|resid| / sigma` was at least as large as this row's. With
nothing changed, the p-values are spread evenly between 0 and 1, so a
cutoff of 0.01 flags 1% of the rows.

1. **Turn on `emit_conformal_p=True` in the spec.** Each row gains
   `conformal_p_<t>`, read before the row is learned. It needs no
   `conformal`.
2. **Set the window it compares against,** `conformal_p_window_rows` in
   rows or `conformal_p_window_size` in clock units. By default it holds
   ten half-lives of rows.
3. **Flag the rows whose p-value is below the cutoff you choose.**

This code reads the p-value on the skewed stream above:

```python
# 1 and 2. The p-value of each row's error, against ten half-lives of earlier rows.
p_spec = rp.spec.ewridge("p", targets=["y"], features=["x0", "x1"], half_life=500.0, emit_conformal_p=True)
p_out = pl.scan_parquet("skew.parquet").rheon.fit_predict([p_spec]).slice(5_000).collect()

# 3. The share of rows each cutoff flags.
p_value = p_out["p"].struct.field("conformal_p_y")
for cutoff in (0.05, 0.01):
    print(f"p below {cutoff}: {(p_value < cutoff).mean():.3f} of the rows")
```

```text
p below 0.05: 0.049 of the rows
p below 0.01: 0.009 of the rows
```

Each cutoff flags its own share of the rows, 4.9% at 0.05 and 0.9% at
0.01, though the noise is skewed: the p-value reads the residuals' own
spread, and assumes no shape for it.

## Keep the coverage when targets arrive late

Under `embargo` or `label_clock`, a row's target arrives after the row was
shown its interval. So the conformal interval learns of a miss only when
the target arrives. Once more than about 50 rows wait for their targets,
for a 90% interval, a fixed `conformal_rate` of 0.05 no longer holds
the interval steady. Past about 150, the interval overshoots and
undershoots, and it is wider on average.
`"auto"`, the default, takes smaller steps the more rows wait for their targets,
counted at each target's arrival and averaged over the model's
half-life, and waits for its first interval until the targets it has seen
outnumber the rows waiting. [Conformal intervals](../DIAGNOSTICS.md#conformal-intervals)
derives the step and measures it on New York's 2013 flights.

1. **Leave `conformal_rate` at `"auto"`, its default,** beside `conformal`
   and the `embargo` or `label_clock` that delays the targets. A number
   fixes the step. With no rows waiting, `"auto"` is 0.05.
2. **Run the query.**
3. **Read the covered share and the mean half-width,** as step 5 of [Put an interval on each
   prediction](#put-an-interval-on-each-prediction) does.

This code learns each row 300 clock units after predicting it, at a row a
clock unit, and compares the two rates with the same stream's targets
learned at once:

```python
# y = 1.0 x0 + 0.5 x1 + noise, Student's t at 3 degrees of freedom, a row each clock unit.
rng = np.random.default_rng(12)
n = 60_000
x0, x1 = rng.standard_normal((2, n))
pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": 1.0 * x0 + 0.5 * x1 + rng.standard_t(3, n) / np.sqrt(3.0)}).write_parquet("late.parquet")
late = pl.scan_parquet("late.parquet")

# The two rates, with the targets at once and 300 clock units later.
common = dict(targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0, half_life=2_000.0, conformal=0.9)
print(f"{'targets':16} {'rate':>5} {'covered':>8} {'half-width':>11}")
for delay, embargo in (("at once", {}), ("300 units later", {"embargo": 300.0})):
    for rate in (0.05, "auto"):
        # 1 and 2. The same ridge, with the targets at once or 300 units later, at each rate.
        spec = rp.spec.ewridge("late", conformal_rate=rate, **embargo, **common)
        rows = late.rheon.fit_predict([spec]).slice(10_000).collect().select("y", pl.col("late").struct.unnest())
        # 3. The share of rows covered, and the mean half-width.
        covered, width = rows.select(
            covered=pl.col("y").is_between(pl.col("lo_y"), pl.col("hi_y")).mean(),
            width=((pl.col("hi_y") - pl.col("lo_y")) / 2).mean(),
        ).row(0)
        print(f"{delay:16} {rate!s:>5} {covered:>8.3f} {width:>11.3f}")
```

```text
targets           rate  covered  half-width
at once           0.05    0.900       1.377
at once           auto    0.900       1.377
300 units later   0.05    0.900       2.384
300 units later   auto    0.900       1.363
```

With the targets at once, the two rates are the same. With each target 300
rows late, both cover 90% of the rows, but the fixed rate's swings make
its half-width 2.38 on average, against 1.36 for `"auto"`, about the
half-width with no delay.

## Check that it worked

Read the covered share and the half-width over many half-lives:

| what you see | what it means | what to do |
|---|---|---|
| a Gaussian interval that covers more than asked, and is wider than the quantile's | the residuals have heavy tails, which inflate `sigma` | serve `conformal`'s `lo` and `hi`, or the `resid_quantiles` interval |
| a conformal interval whose misses fall mostly on one side | the residuals are skewed | set `conformal_symmetric=False` |
| a conformal interval at the coverage asked, but much wider under a delay than without one | the interval overshoots, since it learns of each miss only when the target arrives | leave `conformal_rate` at `"auto"`, the default, rather than a number |
| a conformal interval slow to recover after the shape of the noise changes | a small rate recovers slowly, and no rate corrects the interval faster than the targets arrive |  choose the rate on an earlier stretch of the stream, as [Choose a model's settings from the stream's own errors](../CALIBRATION.md) chooses any setting |
| a conformal interval whose share of rows covered sits off the coverage asked, under a `weight` column | each step is scaled by the row's weight over the mean weight, so a heavy row's miss counts for more, and the share of rows covered can sit on either side of the coverage asked | nothing, where the heavy rows are the ones whose coverage matters; otherwise, fit a second spec without `weight` for the interval |
