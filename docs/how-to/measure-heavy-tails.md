<!-- kind: how-to -->
# Measure heavy tails

This how-to is for anyone who sets a threshold on a model's residuals on a
stream, such as `drift_threshold`, and wants it to hold its false-alarm
rate. It measures the residuals' tails over a stretch known to be stable,
sets `drift_threshold` from them, and counts each detector's flags. It
also measures the tails of a series itself, with a distribution fitted to
it or a sketch of its quantiles, and forecasts a return's variance, its
jumps and its correlation with another.

## Prerequisites

These steps need the library, a linear model and a stable stretch:

- rheon installed with Polars, and numpy to make the example's data.
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) of one of the
  linear models, such as `ewridge`, which take `emit_tails`,
  `emit_sigma` and `emit_drift`. [What each costs, and which models take
  it](../DIAGNOSTICS.md#what-each-costs-and-which-models-take-it) lists
  them.
- A stretch of the stream known to be stable, long enough to average a
  noisy kurtosis over: the recipe uses 19,000 rows.

## Set a threshold from the tails

A detector tuned on Gaussian residuals fires more often on residuals with
heavy tails, because large residuals are more common there, and nothing
has broken. So measure the tails before setting a threshold. [Are its
tails heavy?](../DIAGNOSTICS.md#are-its-tails-heavy) defines the fields
and gives the table of `drift` flags by kurtosis and threshold that step 3
reads.

1. **Turn on `emit_tails=True` and `emit_sigma=True` in the spec.** Each
   row gains `skew_<t>`, `kurtosis_<t>` (excess: 0 for a Gaussian),
   `jarque_bera_<t>` and `sigma_<t>` for each target `<t>`.
2. **Fit the stable stretch, and take the mean of `kurtosis_<t>` over it,
   from where the diagnostics start.** They start about 4.3 half-lives in,
   so the recipe reads from row 1,000 at a half-life of 200. A windowed
   kurtosis is itself noisy under heavy
   tails, so read its mean over a long stretch, not one row.
3. **Choose `drift_threshold` from that mean by [the table of `drift` flags](../DIAGNOSTICS.md#are-its-tails-heavy):** 20 below 4,
   30 below 10, 50 below 30, and 80 at 30 or more. These are for a
   stream without a clock column, where a row is one unit. With a clock,
   `drift_threshold` is required and is in `sigma` times clock units, so
   multiply the table's value by the clock's usual step between rows.
4. **Take `sigma_<t>`'s median over the stretch as its level.** A rise of
   `sigma` past twice that level reads a change of spread on heavy tails.
5. **Fit the stream with `emit_drift=True` and the threshold chosen,** and
   count each detector's flags.

This code makes 200,000 stable rows whose noise is Student's t with 3
degrees of freedom, then 20,000 rows where the noise is three times as
large. It measures the tails over the first 20,000 rows, sets the
threshold, and counts each detector's flags before the break and its
first flag after it:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# 200,000 rows of a stable relation whose noise is Student's t with 3 degrees of freedom, then
# 20,000 rows where the noise is three times as large.
rng = np.random.default_rng(6)
n, at = 220_000, 200_000
x0, x1 = rng.standard_normal((2, n))
noise = rng.standard_t(3, n) * np.where(np.arange(n) >= at, 3.0, 1.0)
pl.DataFrame({"x0": x0, "x1": x1, "y": 1.0 * x0 + 0.5 * x1 + noise}).write_parquet("tails.parquet")
tails_stream = pl.scan_parquet("tails.parquet").with_row_index("row")

# 1 and 2. Read the tails over a stretch known to be stable: the mean of kurtosis over rows 1,000-19,999.
stable = rp.spec.ewridge(
    "m", targets=["y"], features=["x0", "x1"], half_life=200.0, emit_tails=True, emit_sigma=True,
)
tails = tails_stream.head(20_000).rheon.fit_predict([stable]).rheon.unnest([stable]).collect()
kurtosis = tails.filter(pl.col("row") >= 1_000)["kurtosis_y"].mean()
print(f"excess kurtosis of the residuals: {kurtosis:.1f}")

# 3 and 4. The threshold that kurtosis calls for, and sigma's level over the stretch.
threshold = 20.0 if kurtosis < 4 else 30.0 if kurtosis < 10 else 50.0 if kurtosis < 30 else 80.0
level = tails.filter(pl.col("row") >= 1_000)["sigma_y"].median()
print(f"drift_threshold {threshold:.0f}; sigma over the stretch {level:.2f}")


# 5. Count each detector's flags over the 200,000 stable rows, and find the break.
def report(name, out, flag):
    false = out.filter(pl.col("row") < at).select(flag.sum()).item()
    found = out.filter((pl.col("row") >= at) & flag)["row"].min()
    print(f"{name:18} {false:>6} flags before the break, first after it {'never' if found is None else f'{found - at} rows in'}")


# Drift at the default threshold, then at the one the kurtosis called for.
for value in [20.0, threshold]:
    spec = rp.spec.ewridge(
        "m", targets=["y"], features=["x0", "x1"], half_life=200.0,
        emit_drift=True, drift_threshold=value, emit_breaks=True, emit_sigma=True,
    )
    out = tails_stream.rheon.fit_predict([spec]).rheon.unnest([spec]).collect()
    report(f"drift at {value:.0f}", out, pl.col("drift_y"))
# Two other detectors, read off the last fit.
report("|cusum_sq| > 3", out, pl.col("cusum_sq_y").abs() > 3)
report("sigma past 2x", out, pl.col("sigma_y") > 2.0 * level)
```

```text
excess kurtosis of the residuals: 16.6
drift_threshold 50; sigma over the stretch 1.63
drift at 20            11 flags before the break, first after it 15011 rows in
drift at 50             1 flags before the break, first after it never
|cusum_sq| > 3       2044 flags before the break, first after it 4717 rows in
sigma past 2x        1270 flags before the break, first after it 126 rows in
```

The stretch reads an excess kurtosis of 16.6, which calls for a
`drift_threshold` of 50. At the default 20, `drift` flagged 11 of the
200,000 stable rows, the rate of 5.6 per 100,000 in [the table of `drift` flags](../DIAGNOSTICS.md#are-its-tails-heavy), and at 50 it
flagged one. Neither found the break: when the noise triples, `sigma`
triples with it, and `drift` scores each residual against `sigma`. Its
first flag after the break at 20 is a false alarm, 15,011 rows in. The
CUSUM of squares flagged 2,044 of the stable rows, 1.0% of them, and found
the break only 4,717 rows in. With an infinite fourth moment, the squares'
own spread swamps a tripling for a long time. Divided by 2, a Gaussian's
variance of `z²`, in place of the measured one, it held on 31% of the
rows of 200 stable streams of the same noise ([Are its tails
heavy?](../DIAGNOSTICS.md#are-its-tails-heavy)), so a flag of it would say
nothing. `sigma` itself, past
twice its level over the stretch, flagged 0.6% of the stable rows and
found the break 126 rows in.

## Choose the detector for heavy tails

Choose by the excess kurtosis measured over the stable stretch:

| the stretch's mean `kurtosis` | to flag a level shift | to flag a change of spread |
|---|---|---|
| under 4 | `drift` with `drift_threshold` at 20, the default without a clock column | `\|cusum_sq\| > 3` |
| 4 or more | `drift` at the threshold [the table of `drift` flags](../DIAGNOSTICS.md#are-its-tails-heavy) gives | `sigma` against its level over the stretch. `cusum_sq` keeps its false alarms near 1% of rows there (0.28% on Gaussian noise), where a Gaussian's variance in its place would give up to 31%, but it is slow to fire |

Where single large residuals move the fit itself, fit a robust model,
`huber` or `quantile`, which limits how far one row moves it.

## Measure a series' own tails

To read how heavy a series' own tails are, such as a return's, and how
large its rare values run, fit a distribution to it or keep a sketch of
its quantiles. Each gives every row a reading from the rows before it.
[Fit a distribution to a target](fit-a-distribution-to-a-target.md) and
[Track a column's quantiles](track-a-columns-quantiles.md) take each
further.

1. **Choose the model.** `dist_fit` fits a distribution by weighted
   maximum likelihood: `family="t"` for Student's t, whose degrees of
   freedom `df_<t>` measure the tails (the lower, the heavier), or `"skewt"`,
   `"ged"`, `"johnsonsu"` or `"nig"` for other shapes. `tdigest` assumes no
   shape and reads the quantiles from a merging t-digest, which grows with
   its `compression` and not with the rows.
2. **List the levels.** `quantiles=[0.01]` writes `q0.01_<t>`, the 1%
   quantile, and on `dist_fit` `es_levels=[0.01]` writes `es0.01_<t>`, the
   mean of the values below it, the expected shortfall. `tdigest` writes
   both for each of its `quantiles`.
3. **Give `half_life`** for a reading that follows a changing series, or
   `float("inf")` to weigh every row the same.

This code fits both to a series with Student's t tails:

```python
# 50,000 values of Student's t at 3 degrees of freedom: its 1% quantile is -4.54, and the mean below it -7.00.
rng = np.random.default_rng(8)
pl.DataFrame({"r": rng.standard_t(3, 50_000)}).write_parquet("returns.parquet")

# 1. A Student's t fitted to the series, and a t-digest of it; every row counts the same.
fit = rp.spec.dist_fit("fit", targets=["r"], family="t", quantiles=[0.01], es_levels=[0.01],
                       half_life=float("inf"))
sketch = rp.spec.tdigest("sketch", targets=["r"], quantiles=[0.01])
out = pl.scan_parquet("returns.parquet").rheon.fit_predict([fit, sketch]).collect()

# 2. Each one's reading at the last row, from the rows before it.
f = out["fit"].struct.unnest().row(-1, named=True)
s = out["sketch"].struct.unnest().row(-1, named=True)
print(f"t fit: df {f['df_r']:.2f}, 1% quantile {f['q0.01_r']:.2f}, mean below it {f['es0.01_r']:.2f}")
print(f"t-digest: 1% quantile {s['q0.01_r']:.2f}, mean below it {s['es0.01_r']:.2f}")
```

```text
t fit: df 2.92, 1% quantile -4.61, mean below it -7.20
t-digest: 1% quantile -4.69, mean below it -7.41
```

The fit finds the 3 degrees of freedom the series was drawn with, and both
read the 1% quantile within 0.15 of the true −4.54. The fit's shortfall,
−7.20, is nearer the true −7.00 than the sketch's, which reads the 500
rows past the quantile alone. Where the shape is unknown, the sketch makes
no assumption, and the fit says how well its shape holds through `pit_<t>`
and `log_score_<t>`.

## Forecast a return's variance, its jumps and its correlation

Heavy tails in returns are often a variance that moves: calm rows and
wild ones in turn. Three models read that, each from the rows before the
row. [Forecast a return's variance](forecast-a-returns-variance.md),
[Forecast the correlation between
returns](forecast-the-correlation-between-returns.md) and [Measure
realized variance and jumps](measure-realized-variance-and-jumps.md) give
each its own steps.

| the question | the model | what it writes |
|---|---|---|
| how large will the next return be? | `garch` | `var_<t>`, the next row's variance; `forecast_rows=[h]` adds `var_h<h>_<t>`, the variance `h` rows on, and `var_sum_h<h>_<t>`, the sum over them |
| how much did it move, and did it jump? | `realized` | `rv_<t>`, the realized variance over a window, `bv_<t>`, the bipower variation, which leaves jumps out, and `lm_jump_<t>`, Lee and Mykland's test of the row's own return |
| how do two returns move together, row by row? | `dcc` | `corr_<a>_<b>`, each pair's correlation, each series standardized by its own GARCH |

1. **Name the returns in `targets`.** `garch` and `dcc` buffer a start
   and fit it by likelihood once its rows identify the process, so their
   first rows are null.
2. **Give `realized` a window,** `window_rows` or `window_size`, and
   `half_life=float("inf")`.
3. **Give `dcc` its `alpha` and `beta` to hold them,** or leave them out to
   learn them. Learned, they are withheld (`not_identified`) until the
   rows tell a moving correlation from a constant one.

This code makes two GARCH(1,1) series whose shocks correlate at 0.5, with
a jump planted in the first:

```python
# Two return series, each a GARCH(1,1) at (0.05, 0.08, 0.9), whose shocks correlate at 0.5,
# and a jump of 20 in the first at row 15,000.
rng = np.random.default_rng(3)
n = 20_000
# The shocks, correlated at 0.5.
z = rng.standard_normal((n, 2)) @ np.linalg.cholesky([[1.0, 0.5], [0.5, 1.0]]).T
# The two variance recursions, row by row.
s, r, var = np.full(2, 2.5), np.zeros((n, 2)), np.zeros(n)
for i in range(n):
    var[i] = s[0]                                       # the first series' true variance at row i
    r[i] = np.sqrt(s) * z[i]
    s = 0.05 + 0.08 * r[i] ** 2 + 0.9 * s
# The jump, and the file the query reads.
r[15_000, 0] += 20.0
pl.DataFrame({"r1": r[:, 0], "r2": r[:, 1], "true_var": var}).write_parquet("pair.parquet")

# Each row's variance forecast, the realized variance over the last 100 returns, and the correlation.
specs = [
    rp.spec.garch("garch", targets=["r1"], forecast_rows=[5]),                    # next row, and the 5 rows after
    rp.spec.realized("realized", targets=["r1"], window_rows=100, half_life=float("inf")),
    rp.spec.dcc("dcc", targets=["r1", "r2"], alpha=0.02, beta=0.95, half_life=float("inf")),   # given, not learned
]
out = pl.scan_parquet("pair.parquet").rheon.fit_predict(specs).collect().with_row_index("row")
# Each model's reading against the truth.
g = out.select("row", "true_var", pl.col("garch").struct.unnest()).filter(pl.col("row").is_between(5_000, 14_000))
print(f"garch: mean |var - true variance| / true variance {((g['var_r1'] - g['true_var']).abs() / g['true_var']).mean():.3f}")
jumps = out.filter(pl.col("realized").struct.field("lm_jump_r1"))["row"]
print(f"realized: {jumps.len()} rows flagged as a jump, row 15,000 among them: {15_000 in jumps}")
corr = out["dcc"].struct.field("corr_r1_r2")
print(f"dcc: correlation over the last 5,000 rows {corr[-5_000:].mean():.2f}; null on {corr.null_count()} rows")
```

```text
garch: mean |var - true variance| / true variance 0.012
realized: 6 rows flagged as a jump, row 15,000 among them: True
dcc: correlation over the last 5,000 rows 0.49; null on 2112 rows
```

`garch`'s forecast is within 1.2% of the variance the series was drawn
with. `realized` flags the planted jump, and five of the other 19,999
rows by chance (`lm_alpha` sets how often). The correlation is null on the
rows of the margins' starts and its own.

## Track a column's skew and kurtosis

`ewm_moments` keeps the moments of a column as the stream runs, each term
a name of your choosing and a table from a column to its power. Under
`kind="standardized"`, `{"wait": 3}` is the skew and `{"wait": 4}` the
kurtosis (3 for a normal, not the excess). A leg written `"x@k"` is the
column `k` rows back, so `{"x": 1, "x@1": 1}` is the first autocorrelation.

1. **Name each term in `terms`, and give `kind="standardized"`** for a
   skew, a kurtosis or a correlation; `"central"`, the default, gives the
   moment itself.
2. **Give `half_life`, or `window_rows` for a window,** and read each term
   by its name on each row, from the rows before it.

This code reads the skew and the kurtosis of a skewed series:

```python
# 50,000 waiting times from a gamma distribution of shape 2: skew 1.41, kurtosis 6.
rng = np.random.default_rng(15)
pl.DataFrame({"wait": rng.gamma(2.0, 1.0, 50_000)}).write_parquet("waits.parquet")

# The skew and the kurtosis of the column, every row counting the same.
shape = rp.spec.ewm_moments(
    "shape", terms={"skew": {"wait": 3}, "kurtosis": {"wait": 4}},   # each term: a column to a power
    kind="standardized", half_life=float("inf"),
)
last = pl.scan_parquet("waits.parquet").rheon.fit_predict([shape]).collect()["shape"].struct.unnest().row(-1, named=True)
print(f"skew {last['skew']:.2f}, kurtosis {last['kurtosis']:.2f}")
```

```text
skew 1.39, kurtosis 5.81
```

Both are within 0.2 of the gamma distribution's own.

## Check that it worked

Count each detector's flags over a stretch known to be stable, as step 5
does. They should be rare. At the threshold the recipe chose, 50,
`drift` flagged one of its 200,000 stable rows, 0.5 per 100,000, near the
0.3 that [the table of `drift` flags](../DIAGNOSTICS.md#are-its-tails-heavy) gives for Student's t with 3 degrees of freedom at 50.

| what you see | what it means | what to do |
|---|---|---|
| `drift` flags on stable rows | the threshold is below what the tails call for | measure the kurtosis again over a longer stretch, and increase `drift_threshold` by [the table of `drift` flags](../DIAGNOSTICS.md#are-its-tails-heavy) |
| `kurtosis_<t>` jumps from row to row | a windowed kurtosis is noisy under heavy tails, and never steadies where the fourth moment is infinite | read its mean over the stretch, not a row's value |
| `jarque_bera_<t>` past 5.99 on most rows | the residuals are not Gaussian | expect heavy tails, and set thresholds as this page does |
| no detector finds a break you planted in the spread | `drift` scores against a `sigma` that grows with the noise | read `sigma` against its level |
