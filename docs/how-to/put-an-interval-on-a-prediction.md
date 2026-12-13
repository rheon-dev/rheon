<!-- kind: how-to -->
# Put an interval on a prediction

Attach calibrated uncertainty bounds to every streaming prediction by comparing Gaussian, residual-quantile, and adaptive conformal intervals. Score intervals with `rp.eval.interval_metrics`, serve multiple or asymmetric coverage levels, compute conformal p-values, and keep delayed-target intervals tight with `conformal_rate="auto"`.

## Prerequisites

Before running these steps, make sure you have:

- rheon installed with Polars, plus NumPy for generating the example streams.
- A linear [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) such as `ewridge` that supports `emit_sigma`, `resid_quantiles`, `conformal`, and `emit_conformal_p` ([What each costs, and which models take it](../DIAGNOSTICS.md#what-each-costs-and-which-models-take-it)).

## Put an interval on each prediction

Every interval field is computed before learning the current row from strictly [out-of-sample](../explanation/out-of-sample.md) residuals, so you can serve it directly with the prediction. See [How wide is its error?](../DIAGNOSTICS.md#how-wide-is-its-error) for each field's formula and distributional assumptions.

1. **Enable the interval diagnostics on your spec.** `emit_sigma=True` adds `sigma_<t>` (residual spread), `resid_quantiles=[0.9]` adds `abs_resid_q0.9_<t>` (exponentially weighted quantile of `|resid|`), and `conformal=0.9` adds `lo_<t>`, `hi_<t>`, and realized `coverage_<t>`.
2. **Run the query.**
3. **Slice past several initial half-lives with `.slice(n)`** while `sigma`, residual quantiles, and the conformal multiplier approach steady state (for example, `.slice(5_000)` drops ten half-lives at a half-life of 500 rows).
4. **Construct each interval:** `pred ± 1.645 · sigma` (Gaussian 90%), `pred ± abs_resid_q0.9` (empirical quantile), or `[lo, hi]` (conformal).
5. **Measure empirical coverage and mean half-width.**

This script compares all three 90% intervals on identical regressions with Gaussian versus unit-variance Student's t(3) noise:

<details>
<summary>Generate synthetic input data (<code>width.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate two 50,000-row streams: identical linear truth with Gaussian vs. unit-variance t(3) noise.
rng = np.random.default_rng(11)
n = 50_000
x0, x1 = rng.standard_normal((2, n))
noise = {"gauss": rng.standard_normal(n), "t3": rng.standard_t(3, n) / np.sqrt(3.0)}
pl.DataFrame({"x0": x0, "x1": x1} | {f"y_{k}": 1.0 * x0 + 0.5 * x1 + v for k, v in noise.items()}).write_parquet("width.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1. Fit one ridge per noise type emitting sigma, 90% |resid| quantile, and 90% conformal bounds.
streams = pl.scan_parquet("width.parquet")
specs = [
    rp.spec.ewridge(
        k, targets=[f"y_{k}"], features=["x0", "x1"], half_life=500.0,
        emit_sigma=True,  # sigma for Gaussian interval pred +/- 1.645 sigma
        resid_quantiles=[0.9],  # abs_resid_q0.9: exponentially weighted 90% quantile of |resid|
        conformal=0.9,  # lo, hi: adaptive conformal bounds targeting 90% coverage
    )
    for k in ("gauss", "t3")
]
# 2 and 3. Stream lazily and drop the first ten half-lives (5,000 rows).
out = streams.rheon.fit_predict(specs).slice(5_000).collect()

# 4 and 5. Compare empirical coverage and mean half-width for all three intervals.
print(f"{'noise':6} {'interval':>20} {'covered':>8} {'half-width':>11}")
for k in ("gauss", "t3"):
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

All three intervals agree on Gaussian noise (`~0.900` coverage, `~1.65` half-width). On Student's t(3) noise, rare extreme residuals inflate `sigma`, making the Gaussian interval over-cover (`92.8%`) at a wider `1.59` half-width, while both quantile and conformal intervals hit `90.0%` at `1.36` and `1.37`. Three additional 200,000-row validation streams (at a half-life of 2,000 rows, measured 2026-11-08) confirm the pattern. The Gaussian interval drifted to `95.1%` on t(2.5) noise and `94.2%` on a scale mixture. On a third stream with a midpoint slope flip and a three-quarter variance jump, Gaussian coverage swung from `91.5%` down to `88.3%` (averaging `90.0%` only by cancellation), whereas `conformal` delivered `90.0%` on all three.

**Use `conformal` (`lo`, `hi`) whenever coverage must hold, and `sigma` when you only need a scale.** Conformal tracking steps a multiplier `m` on `sigma` and serves `pred ± m · sigma`, holding long-run coverage regardless of residual shape while adapting immediately whenever `sigma` moves.

## Score a conformal interval in one call

Use `rp.eval.interval_metrics(out, spec)` to score conformal intervals directly without manual Polars expressions. Pass the spec dict so the function reads `nominal_coverage` automatically.

1. **Call `rp.eval.interval_metrics(out, spec)`** on the post-warm-up output from [Put an interval on each prediction](#put-an-interval-on-each-prediction).
2. **Inspect `coverage` against `nominal_coverage`, plus `mean_width`, `winkler`, and `ssc`.** `winkler` combines width with a `2 / (1 − coverage)` penalty per unit outside the interval (lower is better). `ssc` reports the worst coverage across `ssc_bins` (default 3) equal-count bins sorted by interval width. An `ssc` far below `coverage` indicates under-coverage on narrow intervals.
3. **Pass `window_rows=` or `group=`** to score across windows or groups separately.

Running on `out` and `specs` from the first script:

```python
# Score both conformal intervals with coverage, width, Winkler score, and SSC.
for spec in specs:
    row = rp.eval.interval_metrics(out, spec).row(0, named=True)
    print(f"{spec['name']:6} coverage {row['coverage']:.3f} of {row['nominal_coverage']}, "
          f"mean width {row['mean_width']:.2f}, winkler {row['winkler']:.2f}, ssc {row['ssc']:.3f}")
```

```text
gauss  coverage 0.900 of 0.9, mean width 3.31, winkler 4.14, ssc 0.874
t3     coverage 0.900 of 0.9, mean width 2.75, winkler 4.46, ssc 0.880
```

Although the t(3) interval is narrower (`2.75` vs. `3.31`) at identical `90.0%` coverage, its tail misses fall farther outside the bounds, producing a higher Winkler score (`4.46` vs. `4.14`).

## Put several levels, or an uneven interval, on each row

Pass a sorted list to `conformal` to serve multiple coverage levels simultaneously (such as 80% and 95%). Bounds are sorted on read so wider intervals never cross narrower ones. On skewed residuals, a symmetric interval concentrates misses in the long tail. Setting `conformal_symmetric=False` tracks lower and upper bounds separately to split misses evenly (`α/2` on each side).

1. **Pass a sorted list of levels to `conformal`,** such as `[0.8, 0.95]`. Output fields become `lo_c<lvl>_<t>`, `hi_c<lvl>_<t>`, and `coverage_c<lvl>_<t>` (for example, `lo_c0.8_y`) instead of `lo_<t>`, `hi_<t>`, and `coverage_<t>`.
2. **Set `conformal_symmetric=False`** when residual tails are asymmetric.
3. **Run the query and check tail miss rates below `lo` and above `hi`** (an even split at 90% misses 5% on each side).

This script fits symmetric (`even`) and asymmetric (`uneven`) 80% and 95% intervals on right-skewed centered exponential noise:

```python
# Generate 50,000 rows with right-skewed zero-mean exponential noise.
rng = np.random.default_rng(13)
n = 50_000
x0, x1 = rng.standard_normal((2, n))
pl.DataFrame({"x0": x0, "x1": x1, "y": 1.0 * x0 + 0.5 * x1 + rng.exponential(1.0, n) - 1.0}).write_parquet("skew.parquet")

# 1 and 2. Fit symmetric vs. asymmetric 80% and 95% conformal intervals.
common = dict(targets=["y"], features=["x0", "x1"], half_life=500.0, conformal=[0.8, 0.95])
levels = [
    rp.spec.ewridge("even", **common),
    rp.spec.ewridge("uneven", conformal_symmetric=False, **common),  # separate lower/upper multipliers
]
out = pl.scan_parquet("skew.parquet").rheon.fit_predict(levels).slice(5_000).collect()

# 3. Compare lower miss rate, upper miss rate, and mean width at both levels.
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

Both specs hit 80% and 95% total coverage. Symmetric `even` pushes `14.1%` of 80% misses and all `5.0%` of 95% misses into the upper tail. Asymmetric `uneven` splits misses evenly (`10%` on each side at 80%, `2.5%` on each side at 95%) and narrows the 95% interval from `4.07` to `3.71`.

## Give each row's error a p-value

While an interval checks a single coverage level, a conformal p-value ranks how extreme each row's normalized residual `|resid| / sigma` is relative to recent history. On a stationary stream, p-values follow Uniform(0, 1), so thresholding at `0.01` flags `1%` of rows regardless of distribution shape.

1. **Set `emit_conformal_p=True` on the spec.** Each row gains `conformal_p_<t>`, computed before learning (works with or without `conformal`).
2. **Optionally set the comparison window** with `conformal_p_window_rows` (rows) or `conformal_p_window_size` (clock units). By default, it holds ten half-lives of rows.
3. **Flag rows where `conformal_p_<t>` falls below your cutoff.**

Evaluating `conformal_p_y` on the skewed stream from `skew.parquet`:

```python
# 1 and 2. Enable out-of-sample conformal p-values over the default ten-half-life window.
p_spec = rp.spec.ewridge("p", targets=["y"], features=["x0", "x1"], half_life=500.0, emit_conformal_p=True)
p_out = pl.scan_parquet("skew.parquet").rheon.fit_predict([p_spec]).slice(5_000).collect()

# 3. Verify empirical flag shares at 5% and 1% cutoffs.
p_value = p_out["p"].struct.field("conformal_p_y")
for cutoff in (0.05, 0.01):
    print(f"p below {cutoff}: {(p_value < cutoff).mean():.3f} of the rows")
```

```text
p below 0.05: 0.049 of the rows
p below 0.01: 0.009 of the rows
```

Even under strong exponential skew, `conformal_p_y` flags `4.9%` at `0.05` and `0.9%` at `0.01`.

## Keep the coverage when targets arrive late

Under `embargo` or `label_clock`, targets arrive after predictions are served, so the conformal tracker learns of each miss only when the delayed target returns. Once more than ~50 rows sit in flight for a 90% interval, a fixed `conformal_rate=0.05` loses stability. Past ~150 pending rows, the multiplier oscillates and inflates average width sharply.

`"auto"`, the default `conformal_rate`, shrinks the step inversely with the exponentially averaged count of pending targets waiting at arrival (at the model's half-life). It also waits for its first interval until seen targets outnumber pending ones. When no rows wait in flight, `"auto"` reproduces fixed `0.05` bit for bit. It works with single levels, multi-level lists (`conformal=[...]`), and asymmetric bounds (`conformal_symmetric=False`). See [Conformal intervals](../DIAGNOSTICS.md#conformal-intervals) for the exact step formula and measurements on New York's 2013 flights.

1. **Leave `conformal_rate` at `"auto"`, its default,** alongside `conformal` and your `embargo` or `label_clock`. A number fixes the step.
2. **Run the query.**
3. **Compare empirical coverage and mean half-width** as in step 5 of [Put an interval on each prediction](#put-an-interval-on-each-prediction).

This script compares `conformal_rate=0.05` against `conformal_rate="auto"` both without delay and under a 300-unit `embargo`:

```python
# Generate 60,000 rows (1 row/clock unit) with unit-variance Student's t(3) noise.
rng = np.random.default_rng(12)
n = 60_000
x0, x1 = rng.standard_normal((2, n))
pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": 1.0 * x0 + 0.5 * x1 + rng.standard_t(3, n) / np.sqrt(3.0)}).write_parquet("late.parquet")
late = pl.scan_parquet("late.parquet")

# Compare fixed 0.05 vs. adaptive "auto" rates with immediate targets and a 300-unit embargo.
common = dict(targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0, half_life=2_000.0, conformal=0.9)
print(f"{'targets':16} {'rate':>5} {'covered':>8} {'half-width':>11}")
for delay, embargo in (("at once", {}), ("300 units later", {"embargo": 300.0})):
    for rate in (0.05, "auto"):
        # 1 and 2. Fit the ridge spec under the chosen delay and conformal_rate.
        spec = rp.spec.ewridge("late", conformal_rate=rate, **embargo, **common)
        rows = late.rheon.fit_predict([spec]).slice(10_000).collect().select("y", pl.col("late").struct.unnest())
        # 3. Measure realized coverage and mean half-width past warm-up.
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
300 units later   0.05    0.900       2.355
300 units later   auto    0.900       1.363
```

With immediate feedback, both settings produce identical results (`1.377`). Under a 300-row embargo, both hold `90.0%` coverage, but fixed `0.05` swells to a `2.355` mean half-width while `"auto"` stays tight at `1.36`, matching the zero-delay benchmark.

## Key parameters

Configure adaptive conformal tracking, asymmetric tails, p-value windows, and interval scoring with these parameters:

| parameter | default | effect |
|---|---|---|
| `conformal` | `None` | Target coverage float (such as `0.9`) or sorted list of levels (such as `[0.8, 0.95]`) emitting `lo_*`, `hi_*`, and `coverage_*`. |
| `conformal_rate` | `"auto"` under `embargo`, `label_clock`, or a formula target; otherwise `0.05` | Multiplier adaptation step size. `"auto"` is `0.05` while no row waits and shrinks inversely with pending in-flight rows. A number fixes the step; a spec written without the key, as in a bank saved by an earlier release, keeps the fixed `0.05`. |
| `conformal_symmetric` | `True` | Tracks one symmetric multiplier around `pred`; set `False` to track lower and upper multipliers separately on skewed residuals. |
| `resid_quantiles` | `None` | List of probability levels emitting exponentially weighted empirical quantiles of `\|resid\|` (`abs_resid_q<lvl>_<t>`). |
| `emit_conformal_p` | `False` | Adds per-row `conformal_p_<t>` ranking `\|resid\| / sigma` over the past ten half-lives (override with `conformal_p_window_rows` or `conformal_p_window_size`). |
| `ssc_bins` (`rp.eval.interval_metrics`) | `3` | Equal-count width strata used to report worst-stratum coverage (`ssc`) alongside `coverage`, `mean_width`, and `winkler`. |

## Check that it worked

Evaluate realized coverage and mean half-width over many half-lives:

| what you see | what it means | what to do |
|---|---|---|
| Gaussian interval over-covers and runs wider than the empirical quantile | heavy residual tails inflate `sigma` | serve `conformal` bounds (`lo`, `hi`) or `resid_quantiles` |
| conformal misses cluster on one side | residuals are skewed | set `conformal_symmetric=False` |
| conformal coverage holds, but width balloons under delayed targets | delayed feedback causes a fixed step to overshoot | leave `conformal_rate` at `"auto"`, its default on a delayed spec, rather than a number |
| conformal interval adapts slowly after a distribution shift | a very small step reacts slowly, and feedback cannot outpace target arrival | tune `conformal_rate` on a prior stretch ([Choose a model's settings from the stream's own errors](../CALIBRATION.md)) |
| unweighted coverage drifts from target level under a `weight` column | steps scale by `w / mean_w`, so weighted coverage matches the target while unweighted row share can differ | leave unchanged if weighted coverage is desired, or run a companion unweighted spec for the interval |

To model conditional quantiles directly as linear functions of features, switch to [`quantile`](../models/regression.md#quantile--robust-regression). For a full parametric predictive density and expected shortfall, use `dist_fit` in [Fit a distribution to a target](fit-a-distribution-to-a-target.md).

## Next steps

Extend this workflow with these related guides and references:

- [Learn targets known late](learn-targets-known-late.md) — pair `embargo` and `label_clock` with `conformal_rate="auto"`.
- [Fit a distribution to a target](fit-a-distribution-to-a-target.md) — estimate parametric quantiles, `pit_<t>`, and expected shortfall with `dist_fit`.
- [Conformal intervals](../DIAGNOSTICS.md#conformal-intervals) — exact adaptive step equations, delay scaling, and validation benchmarks.
- [Monitor readiness, standard errors, calibration, and breaks](../tutorials/monitor-and-diagnose-a-stream.md) — end-to-end tutorial auditing conformal coverage across a regime break.
