<!-- kind: how-to -->
# Check a coefficient's standard error

Compute plain, heteroskedasticity-robust (`hc0`, `hc2`), Newey-West (`hac`), session-clustered (`cluster`), and M-estimator (`huber`, `quantile`) standard errors on streaming regression coefficients. Expand them into scalar columns with `.rheon.unnest` and pick the estimator that matches your residual structure.

## Prerequisites

Before running these steps, make sure you have:

- rheon installed with Polars, plus NumPy for generating the example streams.
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) supporting standard errors: unconstrained `ewridge` and `rls` take both `emit_se_coef` and `emit_robust_se`, `huber` (default Huber norm) and `quantile` take `emit_robust_se`, and `kalman` takes `emit_se_coef` ([Which models take each diagnostic](../DIAGNOSTICS.md#what-each-costs-and-which-models-take-it)). Constrained specs refuse `emit_robust_se`.
- For errors correlated within sessions (such as trading days): a `session` column whose contiguous runs define clusters.
- For a forward-looking [target](../GLOSSARY.md#the-model-bank-and-what-it-reads): its horizon in rows — given by `embargo=` on an unclocked spec, or `horizon_rows=` on a clocked spec.

## Compare the standard errors

Plain `se_coef` assumes independent, constant-variance residuals. When a target sums the next `h` shocks, consecutive targets share `h − 1` shocks and produce serially correlated residuals. Against a persistent feature, plain t-statistics then inflate by roughly `sqrt(h)`. See [Can its t be trusted?](../DIAGNOSTICS.md#can-its-t-be-trusted) for exact formulas and horizon rules, and [A target that looks ahead](../explanation/out-of-sample.md#a-target-that-looks-ahead) for why forward targets are learned after a delay.

1. **Declare the target horizon on the spec:** set `embargo=h` without a clock, or `horizon_rows=h` with a clock. `se_coef_hac` reads every lag below `h` at full weight (`hac_kernel="truncated"`, the default), with Newey-West at `2 × h` lags as each coefficient's floor.
2. **Turn on `emit_se_coef=True` and `emit_robust_se=True`.** Every row emitting `coef` also emits `se_coef`, `se_coef_hc0`, and (with a positive horizon or `robust_se_lags`) `se_coef_hac`, aligned with `coef` (intercept first). Chaining `.rheon.unnest([spec])` expands `se_coef`, `se_coef_hc0`, `se_coef_hc2`, `se_coef_hac`, and `se_coef_cluster` into one scalar column per coefficient (`se_coef_hc0_<target>_<term>`, `se_coef_hc2_<target>_<term>`, `se_coef_cluster_<target>_<term>`, and so on).
3. **Run the query and divide each coefficient by its standard error** to compute t-statistics.
4. **Compare all three standard errors.** When `se_coef_hac` far exceeds `se_coef`, serial correlation is present and plain t-statistics are overstated.

This script fits 100 independent streams of 3,000 rows in one pass. Each target sums the next `h = 10` shocks independent of a persistent feature `x` (true slope `0`), so a valid 5% test should reject on roughly 5% of streams:

<details>
<summary>Generate synthetic input data (<code>overlap.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 100 streams of 3,000 rows: AR(1) feature x (0.95) and h=10 overlapping future noise shocks.
rng = np.random.default_rng(4)
streams, n, h = 100, 3_000, 10
frames = []
for s in range(streams):
    x = np.zeros(n)
    u = rng.standard_normal(n)
    for i in range(1, n):
        x[i] = 0.95 * x[i - 1] + u[i]
    # Sum the next h shocks so adjacent targets share h - 1 shocks (true slope on x is 0).
    e = rng.standard_normal(n + h)
    fwd = np.convolve(e, np.ones(h), "valid")[1 : n + 1]  # e[i+1] + ... + e[i+h]
    frames.append(pl.DataFrame({"stream": s, "x": x, "fwd": fwd}))
pl.concat(frames).write_parquet("overlap.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

overlap = pl.scan_parquet("overlap.parquet")

# 1 and 2. Fit one model per stream emitting plain, HC0, and HAC standard errors.
model = rp.spec.ewridge(
    "m", targets=["fwd"], features=["x"], half_life=float("inf"), group="stream",
    embargo=h,  # hold each row h rows until its forward target is known
    emit_se_coef=True,  # se_coef: assumes independent, homoskedastic residuals
    emit_robust_se=True,  # se_coef_hc0 plus se_coef_hac over the 10-row overlap
)
# 3. Extract each stream's final slope estimate and standard errors.
out = overlap.rheon.fit_predict([model]).collect()
last = out.group_by("stream", maintain_order=True).last().select(pl.col("m").struct.unnest())
slope = last.select(
    coef=pl.col("coef").list.get(1),  # index 1 corresponds to x ([intercept, x])
    se=pl.col("se_coef").list.get(1),
    hc0=pl.col("se_coef_hc0").list.get(1),
    hac=pl.col("se_coef_hac").list.get(1),
)
# 4. Compare empirical slope std across the 100 streams against median SEs and 5% rejection rates.
print(f"the slope's spread over the {streams} streams: {slope['coef'].std():.4f}")
for se in ["se", "hc0", "hac"]:
    rejected = (slope["coef"] / slope[se]).abs().gt(1.96).mean()
    print(f"{se:4} median {slope[se].median():.4f}, |t| > 1.96 on {rejected:.0%} of the streams")
```

```text
the slope's spread over the 100 streams: 0.0546
se   median 0.0188, |t| > 1.96 on 44% of the streams
hc0  median 0.0187, |t| > 1.96 on 43% of the streams
hac  median 0.0542, |t| > 1.96 on 5% of the streams
```

Across the 100 streams, the estimated slope has an empirical standard deviation of `0.0546`. `se_coef` estimates `0.0188` — `2.9×` too small (near `sqrt(10) = 3.2`) — causing false rejections on 44% of streams. `se_coef_hc0` performs identically (`43%`) because error variance does not depend on `x`. The bias comes purely from serial correlation. `se_coef_hac` recovers `0.0542` and cuts rejections to 5%: it reads the 10 lags the overlap spans at full weight, where Newey-West's triangle at 20 lags read `0.0503` and 8%.

## Read a session's errors as one cluster

Rows within the same trading day often share unobserved day-level shocks, making residuals correlated anywhere inside a day yet independent across days. When a feature also shifts day to day, row-level standard errors overstate precision. Setting `"cluster"` in `robust_se_types` sums scores within each contiguous `session` run and computes session-clustered standard errors (`se_coef_cluster`).

1. **Declare the session column** with `session=` and `session_gap=`. Each contiguous run of one session value forms a cluster (a value that reappears later starts a new cluster).
2. **Set `emit_robust_se=True` and `robust_se_types=["hc0", "cluster"]`.** Rows carrying `coef` gain `se_coef_cluster` beside `se_coef_hc0`.
3. **Run the query and compare `se_coef_cluster` against `se_coef`.** A much larger clustered SE confirms within-session correlation.

This script fits 100 streams of 40 days (50 rows per day) where both `x` and `y` contain shared day-level shocks and the true slope is `0`:

<details>
<summary>Generate synthetic input data (<code>days.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 100 streams of 40 days (50 rows/day) with shared daily shocks in x and y (true slope 0).
rng = np.random.default_rng(7)
streams, days, per_day = 100, 40, 50
frames = []
for s in range(streams):
    # Add daily common components to both x and y within each stream.
    day = np.repeat(np.arange(days), per_day)
    x = rng.standard_normal(days)[day] + 0.5 * rng.standard_normal(days * per_day)
    y = rng.standard_normal(days)[day] + rng.standard_normal(days * per_day)
    frames.append(pl.DataFrame({"stream": s, "day": day, "x": x, "y": y}))
# Write to Parquet and scan lazily.
pl.concat(frames).write_parquet("days.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

by_day = pl.scan_parquet("days.parquet")

# 1 and 2. Fit one model per stream emitting plain, HC0, and session-clustered standard errors.
model = rp.spec.ewridge(
    "m", targets=["y"], features=["x"], half_life=float("inf"), group="stream",
    session="day", session_gap=0.0,  # treat each contiguous day as one cluster with zero inter-day decay
    emit_se_coef=True, emit_robust_se=True, robust_se_types=["hc0", "cluster"],
)
# 3. Compare final slope spread against median SEs and 5% rejection rates across the 100 streams.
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
se      median 0.0289, |t| > 1.96 on 67% of the streams
hc0     median 0.0286, |t| > 1.96 on 68% of the streams
cluster median 0.1196, |t| > 1.96 on 9% of the streams
```

Plain `se_coef` and `se_coef_hc0` both read near `0.029` against the true `0.128` spread, falsely rejecting on two-thirds of streams (`67%` and `68%`). `se_coef_cluster` reads `0.1196` and drops rejections to `9%`. Because it applies no small-sample finite-cluster inflation, 40 sessions still read slightly small. Use clustered SEs on streams with many sessions.

## Choose the standard error to read

Pick the estimator whose assumptions match your residual behavior:

| residual structure | field to read | spec setting |
|---|---|---|
| forward-looking target with overlapping windows | `se_coef_hac` | `emit_robust_se=True` with `horizon_rows` / `embargo`, or explicit `robust_se_lags` (Newey-West at that count) |
| spread varying with features (heteroskedastic) | `se_coef_hc0` | `emit_robust_se=True` |
| one-step target, independent and constant spread | `se_coef` | `emit_se_coef=True` |
| heteroskedastic under a short half-life | `se_coef_hc2` | `emit_robust_se=True`, `robust_se_types=["hc0", "hc2"]` (`ewridge`, `rls` only) |
| correlated within sessions, independent across sessions | `se_coef_cluster` | `emit_robust_se=True`, `robust_se_types=["hc0", "cluster"]`, and `session=` |
| robust regression (`huber` or `quantile`) | `se_coef_hc0` (and `se_coef_cluster` with `session=`) | `emit_robust_se=True` |

**Why `se_coef_hc2` helps under short half-lives.** `se_coef_hc0` uses raw out-of-sample residuals, which include both noise and estimation error (`1 + h`), making it slightly conservative on fast-decaying fits. On `ewridge` and `rls`, `se_coef_hc2` divides each residual by its row's `error_inflation`, stripping out estimation-error inflation. Plain `se_coef` on `ewridge` and `ar` likewise reads the deflated noise standard deviation rather than predictive spread, avoiding warm-up inflation under `error_inflation_form="bound"`. On penalized `ewridge` fits, robust sandwich breads include the ridge matrix to match the solved system.

**M-estimator sandwiches on `huber` and `quantile`, expanded with `rheon.unnest`.** On `huber` (default Huber norm), `emit_robust_se=True` computes the clamped-score M-estimator sandwich in `se_coef_hc0`. On `quantile`, it computes the `QuantReg` robust sandwich in `se_coef_hc0` using an online Epanechnikov kernel density estimate at the quantile. Neither `huber` nor `quantile` accepts `"hc2"`, though both support `"cluster"` with `session=`. Calling `.rheon.unnest(specs)` automatically splits `se_coef_hc0`, `se_coef_hc2`, and `se_coef_cluster` into one scalar column per coefficient (`se_coef_hc0_<target>_<term>`, `se_coef_hc2_<target>_<term>`, `se_coef_cluster_<target>_<term>`):

```python
# Fit Huber, median quantile (with session clustering), and HC2 ridge sandwiches on stream 0.
m_specs = [
    rp.spec.huber("huber_se", targets=["y"], features=["x"], half_life=float("inf"), emit_robust_se=True),
    rp.spec.quantile(
        "q50_se", targets=["y"], features=["x"], quantile=0.5, half_life=50.0,
        session="day", session_gap=0.0, emit_robust_se=True, robust_se_types=["hc0", "cluster"],
    ),
    rp.spec.ewridge(
        "hc2_se", targets=["y"], features=["x"], half_life=50.0,
        emit_robust_se=True, robust_se_types=["hc0", "hc2"],
    ),
]
# rheon.unnest expands se_coef_hc0, se_coef_hc2, and se_coef_cluster into per-coefficient columns.
m_se = (
    by_day.filter(pl.col("stream") == 0)
    .rheon.fit_predict(m_specs)
    .rheon.unnest(m_specs, separator="__")
    .tail(1)
    .select(
        "huber_se__se_coef_hc0_y_x",
        "q50_se__se_coef_hc0_y_x",
        "q50_se__se_coef_cluster_y_x",
        "hc2_se__se_coef_hc0_y_x",
        "hc2_se__se_coef_hc2_y_x",
    )
    .collect()
)
```

On one-step targets, verify homoskedasticity and independence directly with `emit_specification=True` ([Find what a model misses](find-what-the-model-misses.md)): trust plain `se_coef` only when both `breusch_pagan` and `ljung_box` stay quiet.

Note that `rheon.gram.coef_stats` (for saved Grams) and `marginal`'s `t_stat` both use Kish's effective sample size without adjusting for serial overlap. Treat `rheon.gram.coef_stats` t-statistics as relative magnitudes, and on `marginal` enable `lags=` and `serial_rule=` ([`rheon.spec.marginal`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.marginal)) to read `t_stat_serial` ([Can its t be trusted?](../DIAGNOSTICS.md#can-its-t-be-trusted)).

## Key parameters

Enable plain and robust coefficient standard errors, declare target overlap, and select sandwich estimators with these parameters:

| parameter | default | effect |
|---|---|---|
| `emit_se_coef` | `False` | Emits plain `se_coef` assuming independent, homoskedastic residuals (`ewridge`, `rls`, `kalman`). |
| `emit_robust_se` | `False` | Emits sandwich standard errors (`se_coef_hc0`, plus `se_coef_hac` when lags exceed zero) on unconstrained `ewridge`, `rls`, `huber`, and `quantile`. |
| `robust_se_types` | `None` (`["hc0"]`) | Selects robust estimators from `"hc0"`, `"hc2"` (`ewridge`/`rls` only), and `"cluster"` (requires `session=`). |
| `horizon_rows` | `None` | Target look-ahead horizon in rows; `se_coef_hac` reads the lags below it at full weight, floored by Newey-West at `2 × horizon_rows` lags. Required alongside `clock` and `embargo`. |
| `hac_kernel` | `None` (`"truncated"`) | The window under a horizon: `"truncated"`, `"bartlett"` (Newey-West at `2 × horizon` alone) or `"trapezoid"`. |
| `robust_se_lags` | `None` | Explicit Newey-West lag count overriding the horizon's window (up to `2^20`). |
| `robust_se_half_life` | `None` (spec `half_life`) | Independent decay half-life for the robust sandwich running sums. |

## Check that it worked

Validate any standard-error configuration on simulated zero-slope streams matching your overlap or session structure: `|t| > 1.96` should reject near 5% of streams. On real streams, compare robust estimators directly against `se_coef`:

| what you see | what it means | what to do |
|---|---|---|
| `se_coef_hac` close to `se_coef` | negligible serial correlation across the tested lags | read either estimator |
| `se_coef_hac` several times `se_coef` | residuals are serially correlated (typical of forward-looking targets) | use `se_coef_hac` |
| `se_coef_cluster` several times `se_coef` | residuals share session-level shocks | use `se_coef_cluster` |
| `ReadinessWarning` saying `ljung_box is null` | the spec uses both `clock` and `embargo` without `horizon_rows`, so the horizon is a span of the clock, which Ljung and Box's test has no form for | pass `horizon_rows=` where the target looks ahead a count of rows, or `horizon_span=0` where it does not look ahead |
| `ReadinessWarning` reporting lags capped at 64 | the horizon inferred from `embargo` exceeds 32 rows | pass explicit `horizon_rows=` (which allocates `2 × horizon_rows` lags) or set `robust_se_lags` directly |

To test whether residuals violate homoskedasticity or independence first, enable `emit_specification=True` in [Find what a model misses](find-what-the-model-misses.md). For Bayesian posterior parameter uncertainty on drifting coefficients, switch to [`kalman`](../models/regression.md#kalman--random-walk-β-dynamic-linear-model) with `emit_se_coef=True`.

## Next steps

Extend this workflow with these related guides and references:

- [Find what a model misses](find-what-the-model-misses.md) — run online Breusch-Pagan and Ljung-Box tests on residuals.
- [Learn targets known late](learn-targets-known-late.md) — configure `embargo` and `label_clock` for forward-looking targets.
- [Can its t be trusted?](../DIAGNOSTICS.md#can-its-t-be-trusted) — exact sandwich formulas, lag defaults, and cluster rules.
- [Monitor readiness, standard errors, calibration, and breaks](../tutorials/monitor-and-diagnose-a-stream.md) — end-to-end tutorial auditing SEs alongside readiness and breaks.
