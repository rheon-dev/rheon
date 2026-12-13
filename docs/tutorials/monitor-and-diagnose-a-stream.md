<!-- kind: tutorial -->
# Monitor readiness, standard errors, calibration, and breaks

Instrument an online regression with streaming [diagnostics](../GLOSSARY.md#fitting-a-model) to audit every stage of a live model's health. Starting from one Parquet stream with clustered noise and a midpoint regime break, you will inspect [warm-up](../GLOSSARY.md#warm-up-and-readiness) [withheld](../GLOSSARY.md#warm-up-and-readiness) rows and compare plain and robust standard errors. Then you will track online calibration and adaptive conformal intervals, and detect the planted [break](../GLOSSARY.md#fitting-a-model) online.

To run the code, install rheon with Polars and NumPy via `pip install "rheon[polars,numpy]"`. Run all five steps in the same Python process inside a writable directory.

Four core concepts guide the workflow:

- A **[gate](../GLOSSARY.md#warm-up-and-readiness)** withholds early predictions during warm-up while the model keeps learning every row.
- A **[switch](../GLOSSARY.md#fitting-a-model)** enables an online diagnostic evaluated strictly from [out-of-sample](../GLOSSARY.md#fitting-a-model) residuals.
- A **robust standard error** accounts for heteroskedasticity or serial correlation when plain standard errors understate coefficient uncertainty.
- A **changepoint detector** tracks posterior run length and changepoint probability directly on incoming columns alongside regression break tests.

## 1. Write a stream with warm-up, clustered noise, and a regime break

Generate 4,000 rows (`t` from `0` to `3,999`) with three [features](../GLOSSARY.md#the-model-bank-and-what-it-reads) (`x0`, `x1`, `x2`) and write them to `monitored.parquet`. Feature `x0` follows a persistent AR(1) process (`0.80`), `x1` carries the reversing slope, and `x2` has true slope `0.0`. Residuals combine AR(1) serial correlation (`0.55`) with heteroskedastic spread (`1.05` whenever `|x1| > 1` or `|x2| > 1`, else `0.35`). At row `2,000`, the regime shifts abruptly: the intercept moves from `0.4` to `−1.6`, the slope on `x1` reverses from `+1.2` to `−1.2`, and the noise spread widens by `1.5×`:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Configure the 4,000-row stream and the midpoint break index.
rng = np.random.default_rng(31)
n, at = 4_000, 2_000
t = np.arange(n, dtype=float)

# Simulate persistent AR(1) feature x0 alongside independent features x1 and x2.
x0 = np.zeros(n)
u0 = rng.standard_normal(n)
for i in range(1, n):
    x0[i] = 0.80 * x0[i - 1] + np.sqrt(1 - 0.80**2) * u0[i]
x1 = rng.standard_normal(n)
x2 = rng.standard_normal(n)

# Build AR(1) autocorrelated, heteroskedastic noise and a midpoint break at row 2,000.
eps = np.zeros(n)
z = rng.standard_normal(n)
for i in range(1, n):
    eps[i] = 0.55 * eps[i - 1] + np.sqrt(1 - 0.55**2) * z[i]
scale = np.where((np.abs(x1) > 1.0) | (np.abs(x2) > 1.0), 1.05, 0.35)
post = np.arange(n) >= at
noise = scale * np.where(post, 1.5, 1.0) * eps

# Plant the pre-break and post-break relationship and write to Parquet.
y = np.where(post, -1.6, 0.4) + 0.8 * x0 + np.where(post, -1.2, 1.2) * x1 + noise
pl.DataFrame({"t": t, "x0": x0, "x1": x1, "x2": x2, "y": y}).write_parquet("monitored.parquet")
stream = pl.scan_parquet("monitored.parquet")
print(f"wrote {n} rows to monitored.parquet (regime break planted at row {at})")
```

```text
wrote 4000 rows to monitored.parquet (regime break planted at row 2000)
```

Every remaining step scans `monitored.parquet` lazily through the same `stream` [query](../GLOSSARY.md#the-model-bank-and-what-it-reads).

## 2. Inspect warm-up gates and withheld rows

Fit four `ewridge` [specs](../GLOSSARY.md#the-model-bank-and-what-it-reads) in one [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) pass (`half_life=200.0`, `clock="t"`, `gap_cap=5.0`) to compare how each readiness gate controls early predictions. Set `emit_error_inflation=True` so every row exposes its per-row `error_inflation_y` leverage factor. Print each gate's exact first [ready](../GLOSSARY.md#warm-up-and-readiness) row alongside its `withheld_reason` counts:

```python
# Configure four readiness gates on the same ridge spec with per-row error inflation enabled.
base = dict(targets=["y"], features=["x0", "x1", "x2"], clock="t", gap_cap=5.0, half_life=200.0)
gate_specs = [
    rp.spec.ewridge("default", emit_error_inflation=True, **base),
    rp.spec.ewridge("strict", max_error_inflation=1.05, emit_error_inflation=True, **base),
    rp.spec.ewridge("min_w", min_weight=100.0, emit_error_inflation=True, **base),
    rp.spec.ewridge("steady", min_settled_frac=0.5, emit_error_inflation=True, **base),
]
gate_out = stream.rheon.fit_predict(gate_specs).collect()

# Summarize each gate's first ready row, its error inflation, and withheld_reason counts.
for spec in gate_specs:
    rows = gate_out.select("t", pl.col(spec["name"]).struct.unnest())
    first = rows.filter(pl.col("pred_y").is_not_null()).row(0, named=True)
    counts = rows["withheld_reason"].drop_nulls().value_counts().sort("withheld_reason")
    held = ", ".join(f"{reason}: {count}" for reason, count in counts.iter_rows())
    print(f"{spec['name']:8} first ready row {first['t']:>3.0f} (error_inflation {first['error_inflation_y']:.3f}) | {held}")
```

```text
default  first ready row  10 (error_inflation 1.937) | above_max_error_inflation: 10
strict   first ready row  45 (error_inflation 1.032) | above_max_error_inflation: 45
min_w    first ready row 123 (error_inflation 1.015) | below_min_weight: 123
steady   first ready row 201 (error_inflation 1.004) | below_min_settled_frac: 201
```

Each gate encodes a different warm-up floor while learning continues on every row:

- `default` (`max_error_inflation=sqrt(2)`) withholds only the opening 10 rows (`above_max_error_inflation`). The gate reads the average over the design, so row 10's own features still see a `1.937` per-row leverage factor.
- `strict` (`max_error_inflation=1.05`) waits until row 45, cutting per-row error inflation down to `1.032`.
- `min_w` (`min_weight=100.0`) withholds 123 rows (`below_min_weight`) until decayed `weight_sum` reaches `100`.
- `steady` (`min_settled_frac=0.5`) waits one full 200-row half-life (`below_min_settled_frac`) and opens at row 201 with error inflation `1.004`.

## 3. Compare plain and robust standard errors

Audit coefficient uncertainty across the stationary pre-break stretch (`t < 2000`) by enabling `emit_se_coef=True`, `emit_robust_se=True`, `robust_se_types=["hc0", "hc2"]`, and `robust_se_lags=8`. Setting `coef_every=0` emits coefficients and all four standard-error estimators on every row. Chaining `.rheon.unnest` unpacks each vector into named scalar columns (`se_coef_y_x0`, `se_coef_hc0_y_x0`, `se_coef_hc2_y_x0`, `se_coef_hac_y_x0`). Over steady pre-break rows (`600` to `1,999`), compare each estimator's median standard error and share of rows where `|(coef − true) / se| > 1.96`:

```python
# Fit the pre-break stretch emitting plain, HC0, HC2, and 8-lag Newey-West standard errors.
se_spec = rp.spec.ewridge(
    "se",
    **base,
    coef_every=0,
    emit_se_coef=True,
    emit_robust_se=True,
    robust_se_types=["hc0", "hc2"],
    robust_se_lags=8,
)
se_rows = (
    stream.filter(pl.col("t") < at)
    .rheon.fit_predict([se_spec])
    .rheon.unnest([se_spec])
    .filter(pl.col("t") >= 600)
    .collect()
)

# Compare median SEs and |t| > 1.96 rates against planted pre-break slopes (rows 600-1,999).
print(f"{'feature':8} {'plain':>16} {'hc0':>16} {'hc2':>16} {'hac':>16}")
for term, truth in [("x0", 0.8), ("x1", 1.2), ("x2", 0.0)]:
    err = (se_rows[f"coef_y_{term}"] - truth).abs()
    cells = []
    # Measure median SE and tail rejection share for each estimator.
    for prefix in ("se_coef", "se_coef_hc0", "se_coef_hc2", "se_coef_hac"):
        se = se_rows[f"{prefix}_y_{term}"]
        rate = (err / se > 1.96).mean()
        cells.append(f"{se.median():.3f} ({rate:4.1%})")
    print(f"{term:8} " + " ".join(f"{cell:>16}" for cell in cells))
```

```text
feature             plain              hc0              hc2              hac
x0          0.032 (14.1%)    0.031 (10.0%)    0.031 (10.0%)     0.046 (1.9%)
x1           0.034 (8.9%)     0.043 (0.0%)     0.043 (0.0%)     0.045 (0.0%)
x2          0.034 (19.2%)    0.042 (12.5%)    0.041 (12.6%)     0.046 (9.3%)
```

Plain `se_coef` assumes independent, constant-variance residuals and understates uncertainty on every feature:

- On persistent `x0`, autocorrelation leaves plain `se_coef` at `0.032` (`14.1%` of rows past `|t| > 1.96`), whereas Newey-West `se_coef_hac` widens to `0.046` and lowers that share to `1.9%`.
- On heteroskedastic `x1` and null feature `x2`, `se_coef_hc0` and `se_coef_hc2` lift the standard error from `0.034` to `0.041–0.043`, reducing excess `|t|` rejections on both features while `se_coef_hac` adjusts for both effects together.

## 4. Check online calibration and adaptive conformal intervals

Track prediction scaling, accuracy, and uncertainty bounds across the entire 4,000-row stream with `emit_calibration=True`, `conformal=0.9`, and `emit_metrics=True`. Compare `calibration_slope_y`, `calibration_intercept_y`, running `r2_y`, empirical 90% coverage (`y` inside `[lo_y, hi_y]`), and mean interval width before the break (`1,000–1,999`), during the transition (`2,000–2,399`), and in the post-break regime (`2,400–3,999`):

```python
# Enable online calibration, running accuracy metrics, and a 90% adaptive conformal interval.
cal_spec = rp.spec.ewridge(
    "cal",
    **base,
    emit_calibration=True,
    conformal=0.9,
    emit_metrics=True,
)
cal_rows = stream.rheon.fit_predict([cal_spec]).rheon.unnest([cal_spec]).collect()

# Compare calibration, running r2_y, 90% interval coverage, and width across three spans.
print(f"{'span':22} {'slope':>6} {'int':>6} {'r2':>6} {'cov':>6} {'width':>6}")
spans = [
    ("pre-break (1000-1999)", 1_000, 1_999),
    ("transition (2000-2399)", 2_000, 2_399),
    ("post-break (2400-3999)", 2_400, 3_999),
]
for name, lo_t, hi_t in spans:
    seg = cal_rows.filter(pl.col("t").is_between(lo_t, hi_t))
    end = seg.tail(1).row(0, named=True)
    cov, width = seg.select(
        cov=pl.col("y").is_between(pl.col("lo_y"), pl.col("hi_y")).mean(),
        width=(pl.col("hi_y") - pl.col("lo_y")).mean(),
    ).row(0)
    print(
        f"{name:22} {end['calibration_slope_y']:6.2f} {end['calibration_intercept_y']:6.2f} "
        f"{end['r2_y']:6.2f} {cov:6.3f} {width:6.2f}"
    )
```

```text
span                    slope    int     r2    cov  width
pre-break (1000-1999)    0.98  -0.01   0.76  0.898   2.83
transition (2000-2399)   1.02  -0.36   0.29  0.902   7.20
post-break (2400-3999)   0.96  -0.21   0.53  0.901   4.23
```

Before row 2,000, predictions sit near ideal calibration (`slope 0.98`, `intercept −0.01`, `r2 0.76`), with `89.8%` empirical coverage at mean width `2.83`. Right after the break, `r2` drops to `0.29` and calibration intercept shifts to `−0.36` while adaptive conformal tracking expands width to `7.20` to preserve `90.2%` coverage. Once the model relearns the reversed slope, width contracts to `4.23`—close to `1.5×` the pre-break width (`2.83 × 1.5 = 4.25`) for the `1.5×` wider post-break noise—while holding `90.1%` coverage.

## 5. Detect the regime break online

Run regression break tests (`emit_breaks=True` with `horizon_rows=4` to apply Newey-West adjustment for the AR(1) residuals) alongside a full-covariance `bocpd` changepoint spec over `["x1", "y"]` in the same bank pass. Count pre-break false alarms (`1,000–1,999`) and find the first post-break crossings of `break_wald_y > 23.5` (the 0.01% `chi2(4)` level), `|cusum_y| > 3`, and `|cusum_sq_y| > 3`. Print `bocpd`'s `p_change` spike and `run_mode` regime start beside the planted row 2,000 break:

```python
# Run regression break tests alongside a full-covariance BOCPD detector in the same bank.
brk_ridge = rp.spec.ewridge("ridge", **base, emit_breaks=True, horizon_rows=4)
brk_bocpd = rp.spec.bocpd(
    "regime",
    features=["x1", "y"],
    covariance_type="full",
    hazard_rows=1000.0,
    prune_below=1e-4,
)
brk = (
    stream.rheon.fit_predict([brk_ridge, brk_bocpd])
    .rheon.unnest([brk_ridge, brk_bocpd], separator="__")
    .collect()
)

# Summarize pre-break false alarms and first post-break flags for each regression test.
rules = {
    "break_wald > 23.5": pl.col("ridge__break_wald_y") > 23.5,
    "|cusum| > 3": pl.col("ridge__cusum_y").abs() > 3.0,
    "|cusum_sq| > 3": pl.col("ridge__cusum_sq_y").abs() > 3.0,
}
for name, cond in rules.items():
    pre_hits = brk.filter(pl.col("t").is_between(1_000, at - 1) & cond).height
    first_hit = brk.filter((pl.col("t") >= at) & cond)["t"].min()
    print(f"{name:18} pre-break hits {pre_hits:>2}, first post-break row {first_hit:.0f}")

# Inspect BOCPD's p_change spike and dated regime start beside the planted break at row 2,000.
pre_max_p = brk.filter(pl.col("t").is_between(500, at - 1))["regime__p_change"].max()
peak = brk.filter(pl.col("t").is_between(at, at + 20)).sort("regime__p_change", descending=True).row(0, named=True)
last = brk.tail(1).row(0, named=True)
dated = int(last["t"]) - int(last["regime__run_mode"])
print(f"bocpd p_change: pre-break max {pre_max_p:.3f}, post-break peak {peak['regime__p_change']:.3f} at row {peak['t']:.0f}")
print(f"bocpd run_mode: {last['regime__run_mode']} at row {last['t']:.0f} -> regime start row {dated} (planted {at})")
```

```text
break_wald > 23.5  pre-break hits  0, first post-break row 2009
|cusum| > 3        pre-break hits  0, first post-break row 2010
|cusum_sq| > 3     pre-break hits  0, first post-break row 2004
bocpd p_change: pre-break max 0.038, post-break peak 0.992 at row 2001
bocpd run_mode: 1998 at row 3999 -> regime start row 2001 (planted 2000)
```

With `horizon_rows=4` accounting for residual autocorrelation, all three regression tests stay completely quiet across rows `1,000–1,999`, then flag the break at rows `2,009` (`break_wald`), `2,010` (`cusum`), and `2,004` (`cusum_sq`). In parallel, `bocpd` catches the joint `(x1, y)` shift immediately: `p_change` jumps from a pre-break maximum of `0.038` to `0.992` at row `2,001`. Subtracting `run_mode` dates the new regime's start to row `2,001`, just one row after the planted break.

## Where to go next

Explore each diagnostic family in greater detail with the guide that matches your goal:

| goal | guide |
|---|---|
| configure warm-up gates and respond to `ReadinessWarning` | [Decide when a model is ready](../how-to/decide-when-a-model-is-ready.md) |
| choose among plain, `hc0`, `hc2`, `hac`, and session-clustered standard errors | [Check a coefficient's standard error](../how-to/check-standard-errors.md) |
| build symmetric, asymmetric, multi-level, or delayed-target conformal intervals | [Put an interval on a prediction](../how-to/put-an-interval-on-a-prediction.md) |
| rescale miscalibrated predictions or run Spiegelhalter tests on probabilities | [Check the scale of a model's predictions](../how-to/check-the-scale.md) |
| combine regression break tests, drift detectors, `corrchange`, and `bocpd` | [Detect a break](../how-to/detect-a-break.md) |
| look up every diagnostic switch, field name, cost, and threshold | [Is the model working?](../DIAGNOSTICS.md) |
| understand diagnostic memories, activation timing, and per-row test streams | [How the diagnostics work](../explanation/how-diagnostics-work.md) |
