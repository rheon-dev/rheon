<!-- kind: how-to -->
# Check a coefficient's standard error

This how-to is for anyone who reads a regression coefficient's t on a
stream and wants to know whether to believe it. It turns on the plain and
the robust standard errors, compares them, and chooses the one whose
assumptions the residuals meet.

## Prerequisites

These steps need the library and a least-squares fit:

- rheon installed with Polars, and numpy to make the example's data.
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) of `ewridge`
  or `rls`, which take `emit_se_coef` and `emit_robust_se`. `huber` and
  `quantile` take `emit_robust_se` alone, and `kalman` takes `emit_se_coef`
  alone ([What each costs, and which models take
  it](../DIAGNOSTICS.md#what-each-costs-and-which-models-take-it)).
- For errors correlated within a session: a column whose runs of one value
  are the sessions, such as the trading day.
- For a [target](../GLOSSARY.md#the-model-bank-and-what-it-reads) that
  looks ahead: its horizon in rows. Without a clock, the spec's `embargo=`
  gives it. With a clock, give `horizon_rows=`, the rows the target looks
  ahead.

## Compare the standard errors

A coefficient's plain standard error assumes residuals that are
independent and equally spread. A target that sums the next `h` rows'
changes shares `h − 1` of them with its neighbor, so its residuals are
correlated. Against a feature that moves slowly, a t that ignores the
overlap is then about `sqrt(h)` times too large. [Can its t be trusted?](../DIAGNOSTICS.md#can-its-t-be-trusted)
defines the three standard errors and how each diagnostic reads the
horizon. [A target that looks
ahead](../explanation/out-of-sample.md#a-target-that-looks-ahead) explains
why its rows are learned late.

1. **Give the spec the target's horizon:** `embargo=h` on a spec with no
   clock, or `horizon_rows=h` on one with a clock. `se_coef_hac`'s lags
   default to twice it.
2. **Turn on `emit_se_coef=True` and `emit_robust_se=True`.** Each row
   that carries `coef` gains `se_coef`, `se_coef_hc0` and `se_coef_hac`,
   laid out like `coef`, the intercept first.
3. **Run the query, and read each standard error beside its coefficient.**
   A t is the coefficient over its standard error.
4. **Compare the three.** Where `se_coef_hac` is much larger than
   `se_coef`, the residuals are correlated, and the plain t is too large.

This code fits 100 streams in one pass, one group each. Each target sums
the next 10 shocks, which the feature knows nothing about, so the true
slope is 0, and a test at 5% should reject on about 5% of the streams:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# 100 independent streams of 3,000 rows. x is persistent (AR(1) at 0.95); the target sums the next
# h = 10 shocks, which x knows nothing about, so its true slope is 0.
rng = np.random.default_rng(4)
streams, n, h = 100, 3_000, 10
frames = []
for s in range(streams):
    x = np.zeros(n)
    u = rng.standard_normal(n)
    for i in range(1, n):
        x[i] = 0.95 * x[i - 1] + u[i]
    # The target sums the next h shocks, so neighboring targets share h - 1 of them.
    e = rng.standard_normal(n + h)
    fwd = np.convolve(e, np.ones(h), "valid")[1 : n + 1]  # e[i+1] + ... + e[i+h]
    frames.append(pl.DataFrame({"stream": s, "x": x, "fwd": fwd}))
pl.concat(frames).write_parquet("overlap.parquet")
overlap = pl.scan_parquet("overlap.parquet")

# 1 and 2. One slope per stream, with its plain, HC0 and HAC standard errors.
model = rp.spec.ewridge(
    "m", targets=["fwd"], features=["x"], half_life=float("inf"), group="stream",
    embargo=h,  # a row's target is known h rows later, and is learned only then
    emit_se_coef=True,  # se_coef: assumes uncorrelated residuals
    emit_robust_se=True,  # se_coef_hc0, and se_coef_hac to 2 * embargo = 20 lags
)
# 3. Each stream's slope and standard errors at its last row.
out = overlap.rheon.fit_predict([model]).collect()
last = out.group_by("stream", maintain_order=True).last().select(pl.col("m").struct.unnest())
slope = last.select(
    coef=pl.col("coef").list.get(1),  # [intercept, x]
    se=pl.col("se_coef").list.get(1),
    hc0=pl.col("se_coef_hc0").list.get(1),
    hac=pl.col("se_coef_hac").list.get(1),
)
# 4. The slope's real spread, and how often each standard error rejects the true 0.
print(f"the slope's spread over the {streams} streams: {slope['coef'].std():.4f}")
for se in ["se", "hc0", "hac"]:
    rejected = (slope["coef"] / slope[se]).abs().gt(1.96).mean()
    print(f"{se:4} median {slope[se].median():.4f}, |t| > 1.96 on {rejected:.0%} of the streams")
```

```text
the slope's spread over the 100 streams: 0.0546
se   median 0.0188, |t| > 1.96 on 44% of the streams
hc0  median 0.0188, |t| > 1.96 on 42% of the streams
hac  median 0.0504, |t| > 1.96 on 8% of the streams
```

The slope estimates spread with a standard deviation of 0.0546 over the
100 streams. `se_coef` puts it at 0.0188, 2.9 times too small, close to
`sqrt(10) = 3.2`, so a t that reads it finds a slope on 44% of the streams
where there is none. `se_coef_hc0` is no better, because the residuals'
spread does not move with `x`: their fault is correlation. `se_coef_hac`
reads 0.0504, near the true spread, and rejects on 8%.

## Read a session's errors as one cluster

Rows of one trading day often share a shock that no feature carries, such
as the day's news. Their residuals are then correlated with each other, at
any distance inside the day, and independent across days. Where a feature
also has a level that changes from day to day, a t that counts each row as
independent is too large. `se_coef_cluster` takes each session as one
cluster, so it reads the day's errors as one draw.

1. **Name the session column:** `session=` with the column, and
   `session_gap=` with the clock step to put at each change of session.
   Each run of one value is a cluster, so a value that comes back after
   another starts a new one.
2. **Turn on `emit_robust_se=True` and give
   `robust_se_types=["hc0", "cluster"]`.** Each row that carries `coef`
   gains `se_coef_cluster` beside `se_coef_hc0`.
3. **Run the query, and compare `se_coef_cluster` with `se_coef`.** Where
   it is much larger, the errors are correlated within the sessions.

This code fits 100 streams of 40 days, 50 rows a day. The feature and the
noise each have a part that all the day's rows share, and the true slope is 0:

```python
# 100 streams of 40 days, 50 rows a day. x has a level that changes from day to day, and the noise
# a shock that all the day's rows share. The target's true slope on x is 0.
rng = np.random.default_rng(7)
streams, days, per_day = 100, 40, 50
frames = []
for s in range(streams):
    # Each stream's day-level x and shocks, and its rows.
    day = np.repeat(np.arange(days), per_day)
    x = rng.standard_normal(days)[day] + 0.5 * rng.standard_normal(days * per_day)
    y = rng.standard_normal(days)[day] + rng.standard_normal(days * per_day)
    frames.append(pl.DataFrame({"stream": s, "day": day, "x": x, "y": y}))
# Saved to a parquet file, and scanned as the stream.
pl.concat(frames).write_parquet("days.parquet")
by_day = pl.scan_parquet("days.parquet")

# 1 and 2. One slope per stream, with its plain, HC0 and cluster-robust standard errors.
model = rp.spec.ewridge(
    "m", targets=["y"], features=["x"], half_life=float("inf"), group="stream",
    session="day", session_gap=0.0,  # each day a cluster; the clock does not step between days
    emit_se_coef=True, emit_robust_se=True, robust_se_types=["hc0", "cluster"],
)
# 3. Each stream's slope and standard errors at its last row, and how often each rejects the true 0.
out = by_day.rheon.fit_predict([model]).collect()
last = out.group_by("stream", maintain_order=True).last().select(pl.col("m").struct.unnest())
slope = last.select(
    coef=pl.col("coef").list.get(1),  # [intercept, x]
    se=pl.col("se_coef").list.get(1),
    hc0=pl.col("se_coef_hc0").list.get(1),
    cluster=pl.col("se_coef_cluster").list.get(1),
)
print(f"the slope's spread over the {streams} streams: {slope['coef'].std():.4f}")
for se in ["se", "hc0", "cluster"]:
    rejected = (slope["coef"] / slope[se]).abs().gt(1.96).mean()
    print(f"{se:7} median {slope[se].median():.4f}, |t| > 1.96 on {rejected:.0%} of the streams")
```

```text
the slope's spread over the 100 streams: 0.1283
se      median 0.0290, |t| > 1.96 on 66% of the streams
hc0     median 0.0286, |t| > 1.96 on 67% of the streams
cluster median 0.1195, |t| > 1.96 on 9% of the streams
```

`se_coef` and `se_coef_hc0` put the slope's spread at about 0.029, where
it is 0.128, so a t that reads them finds a slope on two thirds of the
streams. `se_coef_cluster` reads 0.1195 and rejects on 9%. It takes no
small-sample factor, and 40 sessions are few clusters, so it reads a
little small. Read it where a stream holds many sessions.

## Choose the standard error to read

Read the standard error whose assumptions the residuals meet:

| the residuals | read | set |
|---|---|---|
| from a target that looks ahead | `se_coef_hac` | `robust_se_lags` at least the horizon in rows; it defaults to twice it |
| with a spread that moves with the features | `se_coef_hc0` | |
| from a one-step target, independent and of one spread | `se_coef` | |
| with a spread that moves with the features, under a short half-life | `se_coef_hc2` | `robust_se_types=["hc0", "hc2"]` |
| correlated within a session, independent across sessions | `se_coef_cluster` | `robust_se_types=["hc0", "cluster"]` and `session=` |
| from `huber` or `quantile` | `se_coef_hc0`, the model's own sandwich | `emit_robust_se=True` |

`se_coef_hc0` reads each row's out-of-sample residual, which carries the
error of the fit that predicted it as well as the noise. So under a short
half-life it reads a little large. `se_coef_hc2` divides each residual by
the row's own error inflation, which takes that error out. `huber`'s
`se_coef_hc0` is its M-estimator's sandwich, with each residual clamped at
the Huber cut. `quantile`'s is the quantile regression's sandwich, over
the errors' density at the quantile. Neither takes `"hc2"`.

On a one-step target, `breusch_pagan` and `ljung_box` test those two
assumptions: turn on
`emit_specification=True`, as [Find what a model
misses](find-what-the-model-misses.md) does, and read `se_coef` only where
both are quiet.

`rheon.gram.coef_stats`, which fits from a Gram, and `marginal`'s `t_stat`
read Kish's size (the effective number of rows of the weighted fit), and are silent
about the overlap. Read `rheon.gram.coef_stats`' t as a scale for comparing
coefficients. For `marginal`, read `t_stat_serial`, which its `lags=` and
`serial_rule=` add ([`rheon.spec.marginal`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.marginal)
gives their values), and which corrects each pair's count for rows that
resemble their neighbors ([Can its t be
trusted?](../DIAGNOSTICS.md#can-its-t-be-trusted)).

## Check that it worked

Fit the same spec on a stream where the true slope is known, as the
recipe does, and count how often `|t| > 1.96` rejects it: near 5% means
the standard error is right. On your own stream, compare `se_coef_hac`
with `se_coef`:

| what you see | what it means | what to do |
|---|---|---|
| `se_coef_hac` near `se_coef` | the residuals are not correlated at the lags tested | read either |
| `se_coef_hac` several times `se_coef` | the residuals are correlated, as a target that looks ahead makes them | read `se_coef_hac` |
| `se_coef_cluster` several times `se_coef` | the errors are correlated within the sessions | read `se_coef_cluster` |
| a `ReadinessWarning` that the horizon is 0 | the spec has a clock and an `embargo`, but no `horizon_rows` | give `horizon_rows=`, the rows the target looks ahead |
| a `ReadinessWarning` that the lags stop at 64 | the horizon read from `embargo` is past 32 rows | give `horizon_rows=`, which takes twice its value in lags, whatever they cost, or set `se_coef_hac`'s lags alone with `robust_se_lags` |
