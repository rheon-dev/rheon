<!-- kind: how-to -->
# Detect a break

Monitor a streaming regression or feature stream for structural [breaks](../GLOSSARY.md#fitting-a-model). Combine residual CUSUM, `break_wald`, drift detectors, `corrchange`, and `bocpd` to spot and date mean, variance, slope, or correlation shifts.

## Prerequisites

Before running these steps, make sure you have:

- rheon installed with Polars, plus NumPy for generating the example streams.
- For regression breaks: a linear [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) such as `ewridge` that supports `emit_breaks` and `emit_drift` ([Which models take each diagnostic](../DIAGNOSTICS.md#what-each-costs-and-which-models-take-it)).
- For feature-only breaks: the columns to monitor in a `corrchange` or `bocpd` spec.

## Test a fit that forgets for a break

A regression can break in three distinct ways: its intercept shifts, its noise level changes, or a slope moves. Because each test is sensitive to a different subset of breaks, turn them on together and inspect which flags fire first. Both CUSUM tests and `drift` read [out-of-sample](../explanation/out-of-sample.md) residuals, whereas `break_wald` compares two regressions directly. By default, each diagnostic matches the model's half-life ([One memory per diagnostic: run once or windowed](../DIAGNOSTICS.md#one-memory-per-diagnostic-run-once-or-windowed)).

1. **Enable `emit_breaks=True` and `emit_drift=True` on the spec.** Each row adds `studentized_<t>`, `cusum_<t>`, `cusum_sq_<t>`, `break_wald_<t>`, and `drift_<t>` per target `<t>` ([Has it broken?](../DIAGNOSTICS.md#has-it-broken)).
2. **Run the query.**
3. **Compare each diagnostic against its threshold:** `|cusum| > 3`, `|cusum_sq| > 3`, `break_wald` above the 0.01% `chi2(k + 1)` critical value for `k` features (21.1 for two features), and `drift` equal to `True`. On stable Gaussian streams at `half_life=200.0`, the first three fire on roughly 0.27%, 0.27%, and 0.011% of rows. Because `cusum_sq` uses a chi-square normal score, both tails stay calibrated and spread drops cross `−3` even at short memories. At `breaks_half_life <= 5`, `studentized` and `cusum_sq` are slightly conservative by up to ~0.7 percentage points at the 5% level.
4. **Inspect the first flagged row and the pattern of flags** using [Which flags fire on each break](#which-flags-fire-on-each-break).

This script plants one break of each kind at row 3,000 across three streams, then prints each flag's first detection row and total pre-break false alarms:

<details>
<summary>Generate synthetic input data (<code>breaks.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate three 6,000-row streams that each break in one distinct way at row 3,000.
rng = np.random.default_rng(3)
n, at = 6_000, 3_000
x0, x1, e = rng.standard_normal((3, n))
after = np.arange(n) >= at
streams = {
    "mean": 1.0 * x0 + 0.5 * x1 + e + 0.5 * after,  # intercept shifts by +0.5 sigma
    "variance": 1.0 * x0 + 0.5 * x1 + e * np.where(after, 2.0, 1.0),  # noise std doubles
    "slope": 1.0 * x0 + np.where(after, -0.5, 0.5) * x1 + e,  # x1 slope flips from +0.5 to -0.5
}
pl.DataFrame({"x0": x0, "x1": x1} | {f"y_{k}": v for k, v in streams.items()}).write_parquet("breaks.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

broken = pl.scan_parquet("breaks.parquet").with_row_index("row")

# 1 and 2. Fit one decaying ridge per stream with windowed break tests and drift detection.
specs = [
    rp.spec.ewridge(
        kind, targets=[f"y_{kind}"], features=["x0", "x1"], half_life=200.0,
        emit_breaks=True,  # break memory defaults to the model's 200-row half-life
        emit_drift=True,  # defaults: drift_delta=0.5, drift_threshold=8.0, cap=4.0
    )
    for kind in streams
]
out = broken.rheon.fit_predict(specs).collect()

# 3. Define threshold rules for all four break flags.
flags = {
    "|cusum| > 3": lambda y: pl.col(f"cusum_{y}").abs() > 3,
    "|cusum_sq| > 3": lambda y: pl.col(f"cusum_sq_{y}").abs() > 3,
    "break_wald > 21.1": lambda y: pl.col(f"break_wald_{y}") > 21.1,
    "drift": lambda y: pl.col(f"drift_{y}"),
}
print(f"{'break':9}" + "".join(f"{name:>19}" for name in flags))
flagged_before = 0
for kind in streams:
    rows = out.select("row", pl.col(kind).struct.unnest())
    cells = []
    # 4. Record the first post-break flag and count pre-break false alarms (rows 1,000-2,999).
    for flag in flags.values():
        first = rows.filter((pl.col("row") >= at) & flag(f"y_{kind}"))["row"].min()
        cells.append("-" if first is None else str(first))
        flagged_before += rows.filter(pl.col("row").is_between(1_000, at - 1) & flag(f"y_{kind}")).height
    print(f"{kind:9}" + "".join(f"{c:>19}" for c in cells))
print(f"flags on rows 1,000-2,999, before any break: {flagged_before}")
```

```text
break            |cusum| > 3     |cusum_sq| > 3  break_wald > 21.1              drift
mean                    3063                  -               3135                  -
variance                   -               3024               3313               3026
slope                      -               3087               3072                  -
flags on rows 1,000-2,999, before any break: 0
```

Each cell shows the first row flagged after row 3,000. Across all 24,000 pre-break flag-rows (four flags over 2,000 rows in three streams), no flag fired — at or below the stable rates in step 3. On the variance break, `cusum_sq` fired first at row 3,024, followed closely by default Page-Hinkley `drift` (`cap=4.0`, `drift_threshold=8.0`) at row 3,026.

Across a planted regime shift (slope flip, level jump, and 1.5× wider noise at row 2,000), `ewridge`'s `break_wald` crosses its threshold, adaptive 90% conformal intervals widen, and `bocpd`'s `run_mode` resets:

![Online break flags, adaptive conformal interval width, and BOCPD run length across a regime shift](../assets/regime-break-monitoring.svg)

### Which flags fire on each break

Setting `drift` aside, the three break statistics separate intercept, variance, and slope breaks by which ones fire and in what order:

| break | `cusum` | `cusum_sq` | `break_wald` |
|---|---|---|---|
| intercept shifted | fires | quiet, or late | fires (the intercept is a coefficient) |
| noise grew | quiet, or late | fires first (median within 20 rows) | quiet, or late |
| slope moved | quiet, or late | fires while the fit adapts | fires |

See [Has it broken?](../DIAGNOSTICS.md#has-it-broken) for 200-stream latency measurements across break types. Alongside gradient fits (`sgd`, `pa`, `ftrl`) or `holt`, CUSUM catches fewer breaks because those models adapt quickly. By contrast, `break_wald` reads features and targets directly and keeps full power on every model with features. Beside `holt`, which tracks only a level, `break_wald` caught 20% of breaks at a memory of 50.

## Choose a drift detector

`emit_drift=True` emits one boolean flag (`drift_<t>`) per target from a residual drift detector. The default Page-Hinkley detector monitors `min(|resid| / sigma, cap)` (default `cap=4.0`, `drift_threshold=8.0`) for upward shifts in residual magnitude. Set `drift_kind` to swap in any of six built-in detectors, passing detector-specific parameters (or the shared `false_alarm_rate`) in `drift_options`:

| `drift_kind` | input read | change detected |
|---|---|---|
| `"page_hinkley"` (default) | `min(\|resid\| / sigma, cap)` | sustained rise in residual spread or large mean shift (at default `drift_delta=0.5`, accumulates above `1.18` sigma or `1.63×` spread; lower `drift_delta` for smaller shifts) |
| `"cusum"` | `resid / sigma` scaled by AR(1) long-run variance (`autocorr_adjust=True` by default) | signed level shift in either direction (sensitive to smaller mean shifts than Page-Hinkley while resisting short-lag autocorrelation) |
| `"adwin"` | `\|resid\|` (Bifet and Gavaldà adaptive window) | change in mean absolute error |
| `"kswin"` | `\|resid\|` (Kolmogorov-Smirnov test of recent vs. older rows; `min_effect_size=0.32` sizes `stat_size=97` and `window_rows=291` at `alpha=1e-4`) | change in error distribution |
| `"ddm"`, `"eddm"` | rate of errors exceeding `error_above` or `error_above_sigma` | rise in error rate (such as classifier errors) |

1. **Set `drift_kind` alongside `emit_drift=True`.**
2. **Pass detector parameters in `drift_options`.** Supported options include `{"false_alarm_rate": 1e-4}` (for `"page_hinkley"`, `"cusum"`, `"adwin"`, and `"kswin"`), `{"cap": 4.0}` for `"page_hinkley"`, `{"autocorr_adjust": True}` for `"cusum"`, `{"delta": 0.002}` for `"adwin"`, and `{"alpha": 1e-4, "min_effect_size": 0.32}` for `"kswin"`. Unrecognized keys are refused. `"cusum"` also accepts `drift_delta` and `drift_threshold` like `"page_hinkley"`, while `"ddm"` and `"eddm"` require `error_above` or `error_above_sigma`.
3. **Measure pre-break false alarms on a stable stretch** to verify that the realized false-alarm rate matches your stream's residual distribution.

This script evaluates four detectors at their defaults on the three streams from `breaks.parquet`, counting flags on the 2,000 rows before the break and the 1,000 rows after it:

```python
# 1 and 2. Run four drift detectors at default settings on all three streams.
detectors = ["page_hinkley", "cusum", "adwin", "kswin"]
drift_specs = [
    rp.spec.ewridge(
        f"{kind}_{detector}", targets=[f"y_{kind}"], features=["x0", "x1"], half_life=200.0,
        emit_drift=True, drift_kind=detector,
    )
    for kind in streams
    for detector in detectors
]
out = broken.rheon.fit_predict(drift_specs).collect()

# 3. Print pre-break flags (rows 1,000-2,999) beside post-break flags (rows 3,000-3,999) and first hit.
print(f"{'break':9}" + "".join(f"{d:>16}" for d in detectors))
for kind in streams:
    cells = []
    for detector in detectors:
        # Count flags before and after the planted break at row 3,000.
        drift = out.select("row", flag=pl.col(f"{kind}_{detector}").struct.field(f"drift_y_{kind}"))
        before = drift.filter(pl.col("row").is_between(1_000, at - 1) & pl.col("flag")).height
        after_break = drift.filter(pl.col("row").is_between(at, at + 999) & pl.col("flag"))
        first = after_break["row"].min()
        cells.append(f"{before} | {after_break.height}" + ("" if first is None else f" @{first}"))
    print(f"{kind:9}" + "".join(f"{c:>16}" for c in cells))
```

```text
break        page_hinkley           cusum           adwin           kswin
mean                0 | 0           0 | 0           0 | 0           1 | 0
variance      0 | 1 @3026     0 | 1 @3024     0 | 1 @3107     1 | 1 @3054
slope               0 | 0           0 | 0           0 | 0           1 | 0
```

Each cell shows `pre-break | post-break` flag counts plus the earliest post-break row. Across the 2,000 shared pre-break rows, `"page_hinkley"`, `"cusum"`, and `"adwin"` produce zero false alarms, while `"kswin"` fires once on the shared pre-break residuals. On the permanent doubled-noise break, `"cusum"` catches it in 24 rows, `"page_hinkley"` in 26 rows, `"kswin"` in 54 rows, and `"adwin"` in 107 rows. Pass `drift_options={"false_alarm_rate": ...}` to tune sensitivity and false-alarm tolerance together.

## Date a break with a test run once

On a non-decaying fit (`half_life=float("inf")`), `emit_breaks=True` runs the classical Brown, Durbin, and Evans CUSUM test over the full stream. Its cumulative sum of studentized residuals crosses a straight boundary once the residual mean shifts.

1. **Configure `half_life=float("inf")`, `emit_breaks=True`, and a `min_weight`.** Requiring `min_weight` keeps noisy warm-up predictions out of the running sum.
2. **Accumulate `studentized_<t>` into the CUSUM path** alongside the count `r` of non-null residuals summed so far.
3. **Compare the path against the 5% boundary `±0.948 (sqrt(T) + 2r / sqrt(T))`,** where `T` is the total number of predicted rows in the monitored horizon (fixed ahead of time in live monitoring).
4. **Take the first boundary crossing as the detection point.** Detection lags the true break by an amount that shrinks with break size, so every row from the crossing onward comes from the post-break regime.
5. **Refit from the crossing row onward.**

This script runs the one-shot CUSUM on a 4,000-row stream whose intercept jumps from `0.2` to `0.7` at row 2,000, then compares full-stream coefficients against refitting from the crossing:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Generate 4,000 rows where the intercept shifts from 0.2 to 0.7 at row 2,000.
rng = np.random.default_rng(2)
n, at = 4_000, 2_000
x0, x1 = rng.standard_normal((2, n))
t = np.arange(n, dtype=float)
y = 0.2 + 0.5 * (t >= at) + 1.0 * x0 + 0.5 * x1 + rng.standard_normal(n)
pl.DataFrame({"t": t, "x0": x0, "x1": x1, "y": y}).write_parquet("shift.parquet")
shift = pl.scan_parquet("shift.parquet")

# 1. Fit an equally weighted ridge with emit_breaks=True and a warm-up floor.
model = rp.spec.ewridge(
    "ols", targets=["y"], features=["x0", "x1"], half_life=float("inf"), min_weight=30.0,
    emit_breaks=True,
)
out = shift.rheon.fit_predict([model]).rheon.unnest([model]).collect()

# 2 and 3. Build the Brown-Durbin-Evans CUSUM path and its 5% boundary over T scored rows.
path = out.select(
    "t",
    path=pl.col("studentized_y").fill_null(0.0).cum_sum(),
    r=pl.col("studentized_y").is_not_null().cum_sum(),
)
T = path["r"].max()
path = path.with_columns(bound=0.948 * (T**0.5 + 2 * pl.col("r") / T**0.5))
# 4. Find the first boundary crossing and inspect the path around the break.
crossed = path.filter(pl.col("path").abs() > pl.col("bound"))["t"].min()
print(f"the path crossed its boundary at row {crossed:.0f}")
for row, value, bound in path.filter(pl.col("t").is_in([1_000.0, 2_000.0, 2_200.0, crossed])).select("t", "path", "bound").iter_rows():
    print(f"  row {row:>5.0f}: path {value:>6.1f}, boundary {bound:.1f}")


# 5. Helper to fit an equally weighted ridge over any lazy query slice.
def coef(query):
    """The coefficients of a fit over every row of the query."""
    bank = rp.ModelBank([rp.spec.ewridge("ols", targets=["y"], features=["x0", "x1"], half_life=float("inf"))])
    bank.fit(query)
    return ", ".join(f"{term} {c:.2f}" for term, c in bank.coef().select("term", "coef").iter_rows())


print(f"every row:              {coef(shift)}")
print(f"from the crossing on:   {coef(shift.filter(pl.col('t') >= crossed))}")
```

```text
the path crossed its boundary at row 2308
  row  1000: path   31.4, boundary 88.9
  row  2000: path   -7.9, boundary 119.0
  row  2200: path   71.0, boundary 125.0
  row  2308: path  128.3, boundary 128.3
every row:              intercept 0.44, x0 1.02, x1 0.50
from the crossing on:   intercept 0.69, x0 0.98, x1 0.48
```

The path wanders near zero before the break (`31` at row 1,000, `−8` at row 2,000). After row 2,000, positive residuals push it to `71` by row 2,200 and past the boundary at row 2,308 (308 rows after the shift). Fitting across all rows blends both regimes (`0.44`, midway between `0.2` and `0.7`), whereas refitting from row 2,308 recovers the new intercept (`0.69`) cleanly.

A slope change on a zero-mean feature leaves the residual mean at zero, so CUSUM will not fire. To catch slope shifts, read `break_wald` on a decaying fit as in [Test a fit that forgets for a break](#test-a-fit-that-forgets-for-a-break). Under `half_life=float("inf")`, `break_wald` is null.

## Act on a break

Choose your action by which flags fire:

| what fires | what it means | what to do |
|---|---|---|
| `cusum` (alone or with `break_wald`) | the intercept shifted | refit from the crossing as in step 5 of [Date a break with a test run once](#date-a-break-with-a-test-run-once), or let a decaying fit adapt |
| `cusum_sq` alone | residual variance changed while coefficients held steady | keep the fit; `sigma` (from `emit_sigma`) and any intervals built on it stay inaccurate until `sigma` adapts |
| `break_wald` and `cusum_sq` without `cusum` | a slope moved if `break_wald` fired first, or variance grew if `cusum_sq` fired first and `break_wald` followed much later (as at rows 3,024 vs. 3,313 in the variance test) | for a slope shift, let the fit adapt or refit from the flag; for a variance shift, keep the fit |
| `drift` | residual magnitude climbed | `drift_action="reset"` resets the model on a `drift` flag (best suited to level shifts); calibrate `drift_threshold` for heavy tails first ([Measure heavy tails](measure-heavy-tails.md)) |

## Watch the features' correlations with `corrchange`

`corrchange` tests whether correlations among feature columns have shifted, without needing a target. Its `kind="sequential"` monitors incoming rows against a baseline history assumed stable. See [`corrchange` in `MODELS.md`](../models/regimes.md#corrchange--has-the-correlation-structure-changed) for all three modes (`"monitor"`, `"sequential"`, and `"window"`) and exact test statistics.

1. **Choose clock spans (`window_size`, `monitor_span`) or row counts (`window_rows`, `monitor_rows`).** On a clocked stream, pass `window_size=` (such as `"5m"`) and `monitor_span=` (such as `"15m"`) in clock units. `max_state_bytes` (default 256 KiB, at most `max_total_bytes`) bounds how many rows a clock span can buffer. On an unclocked stream, pass `window_rows=` and `monitor_rows=`. Do not mix clock-span and row-count arguments. Each sequential cycle holds the baseline history, then tests incoming rows up to `monitor_span` (or `monitor_rows`), ending early on a flag before starting a new history. (`kind="monitor"` checks stability within the baseline itself.)
2. **Tune `boundary_gamma` when early detection matters.** Positive values (up to `0.49`) lower the boundary early in each monitoring period so shifts right after the baseline are caught sooner, while late shifts are caught later in the cycle. Each monitored correlation is tested on Fisher's scale at its exact variance, keeping false-alarm rates controlled across `boundary_gamma`. Measured on Wied and Galeano's GARCH pairs and Gaussian pairs across histories of 50 to 1,000 rows at nominal `0.05`:

   | `boundary_gamma` | shift soon after baseline | stable cycles flagged (nominal 0.05) |
   |---|---|---|
   | 0 (default) | caught latest | 0.051 to 0.083 |
   | 0.45 | caught soonest | 0.047 to 0.074 |

   By comparison, the original paper's detector (which compared correlations after only two monitored rows) flagged `0.106` to `0.174` of stable cycles at `0.45` in Table 2, and up to a third at correlation `0.6`.

3. **With three or more columns, set `alpha_adjust="holm"` and `emit_n_flagged=True`.** By default, `alpha` is split equally across all feature pairs (`alpha_adjust="bonferroni"`). Holm-Bonferroni step-down (`alpha_adjust="holm"`) orders pairs by evidence and tests successive pairs at higher thresholds, catching at least as many shifts as Bonferroni at the same family-wise false-alarm rate. Adding `emit_n_flagged=True` emits `n_flagged` (`Int64`), counting how many pairs crossed at the adjusted level (`0` or `1` under `scalar=True` or `kind="window"`, null when no report is due or withheld). Under `kind="window"`, one permutation test covers all pairs jointly, so non-default `alpha_adjust` values are refused.
4. **Run the query and inspect rows where `flag` is `True`.** Each report carries `stat`, `crit`, `since_flag`, `since_change` (on flags), and `n_flagged` when enabled.

The first script plants a correlation jump from `0.0` to `0.7` at row 560 (60 rows into monitoring) and compares detection latency across `boundary_gamma`:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Generate 1,500 rows of two columns uncorrelated until row 560, then correlated at 0.7.
rng = np.random.default_rng(10)
n, at = 1_500, 560
rho = np.where(np.arange(n) < at, 0.0, 0.7)
a, e = rng.standard_normal((2, n))
pl.DataFrame({"a": a, "b": rho * a + np.sqrt(1 - rho**2) * e}).write_parquet("corr.parquet")
pairs = pl.scan_parquet("corr.parquet").with_row_index("row")

# 1 to 4. Compare sequential detection rows across three boundary_gamma values.
for gamma in [0.0, 0.25, 0.45]:
    watch = rp.spec.corrchange(
        "watch", features=["a", "b"],
        kind="sequential",
        window_rows=500,  # 500-row stable baseline history ...
        monitor_rows=1000,  # ... followed by up to 1,000 monitored rows
        boundary_gamma=gamma,
    )
    out = pairs.rheon.fit_predict([watch]).rheon.unnest([watch]).collect()
    print(f"boundary_gamma {gamma}: flags at rows {out.filter(pl.col('flag'))['row'].to_list()}")
```

```text
boundary_gamma 0.0: flags at rows [628]
boundary_gamma 0.25: flags at rows [597]
boundary_gamma 0.45: flags at rows [593]
```

The shift at row 560 is flagged 68 rows after the change at `0.0`, 37 rows after at `0.25`, and 33 rows after at `0.45`. The following cycle starts cleanly inside the new regime and produces zero false alarms at any `boundary_gamma`.

On a timestamped multi-column stream, use `window_size` and `monitor_span` with `alpha_adjust="holm"` and `emit_n_flagged=True` so spans follow clock time and you see how many feature pairs shifted together:

<details>
<summary>Generate synthetic input data (<code>corr_clocked.parquet</code>)</summary>

```python
from datetime import datetime

import numpy as np
import polars as pl

# Build a 25-minute one-second stream where (a, b) and (a, c) turn correlated after 8 minutes.
rng_cc = np.random.default_rng(19)
n_cc = 1_500
rho_cc = np.where(np.arange(n_cc) < 480, 0.0, 0.7)
a_cc, e_b, e_c = rng_cc.standard_normal((3, n_cc))
ts_cc = pl.datetime_range(datetime(2024, 1, 2, 9, 30), datetime(2024, 1, 2, 9, 55), "1s", closed="left", eager=True)
pl.DataFrame({
    "ts": ts_cc,
    "a": a_cc,
    "b": rho_cc * a_cc + np.sqrt(1 - rho_cc**2) * e_b,
    "c": rho_cc * a_cc + np.sqrt(1 - rho_cc**2) * e_c,
}).write_parquet("corr_clocked.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Monitor 5-minute baselines over 15-minute spans with Holm-Bonferroni adjustment and pair counts.
clocked_watch = rp.spec.corrchange(
    "clocked_watch",
    features=["a", "b", "c"],
    kind="sequential",
    clock="ts",
    gap_cap="1m",
    window_size="5m",
    monitor_span="15m",
    alpha_adjust="holm",
    emit_n_flagged=True,
)
clocked_flags = (
    pl.scan_parquet("corr_clocked.parquet")
    .rheon.fit_predict([clocked_watch])
    .rheon.unnest([clocked_watch])
    .filter(pl.col("flag"))
    .select("ts", "stat", "crit", "n_flagged")
    .collect()
)
```

**Treat a contiguous run of `kind="window"` flags as a single break.** Window mode compares two adjacent windows on every row against a permutation quantile at level `alpha` (default `0.05`). Because windows sliding by one row overlap almost completely, a crossing produces a run of flags. On a stationary stream, a stretch one window long contains at least one flag roughly a third of the time. Set `change_action="reset"` to empty both windows on each flag so every change produces one flag.

## Date a regime with `bocpd`

`bocpd` tracks a posterior distribution over run length `r` (rows elapsed since the last break), telling you the age of the current regime. See [`bocpd` in `MODELS.md`](../models/regimes.md#bocpd--how-long-has-this-regime-lasted) for its recursion and [Choose a changepoint hazard](choose-a-changepoint-hazard.md) for setting expected regime length.

**Date breaks with `run_mode` rather than `p_change`.** Under `hazard_rows`, `p_change` equals `P(r ≤ 1)` from the single newest row (under `hazard`, the probability that this row began a new run). Subtle breaks such as a variance jump barely move `p_change` — peaking at `0.02` over the 50 rows after volatility quadruples in [`bocpd` in `MODELS.md`](../models/regimes.md#bocpd--how-long-has-this-regime-lasted). See *Reading p_change and run_mode* in [`rheon.spec.bocpd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bocpd) for measurements across three break types.

1. **Create a `bocpd` spec over your features with a hazard.** Pass `group=` to track one independent regime per series.
2. **Run the query** to obtain `run_mode` and `p_change` on each row.
3. **Read current regime age from `run_mode`** (the most probable run length before the current row).
4. **Compute the regime start row by subtracting `run_mode` from the row index.** With `group=`, count rows within each group using `pl.int_range(pl.len()).over(<group>)`, because `run_mode` counts per-group rows rather than global stream rows.

This script interleaves two stocks whose volatility quadruples at different per-stock rows (600 for `A`, 1,300 for `B`), then compares per-stock indexing against global stream indexing:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Generate two interleaved stocks whose volatility quadruples at different per-stock rows.
rng = np.random.default_rng(11)
n = 2_000
breaks = {"A": 600, "B": 1_300}  # planted break index within each stock
frames = []
for stock, at in breaks.items():
    scale = np.where(np.arange(n) < at, 1.0, 4.0)
    frames.append(pl.DataFrame({"stock": stock, "i": np.arange(n), "ret": rng.standard_normal(n) * scale}))
pl.concat(frames).sort("i", "stock").write_parquet("regimes.parquet")

# 1 and 2. Run one bocpd detector per stock with a 500-row expected run length.
runs = rp.spec.bocpd("regime", features=["ret"], group="stock", hazard_rows=500.0)
out = pl.scan_parquet("regimes.parquet").rheon.fit_predict([runs]).rheon.unnest([runs]).collect()
# 3 and 4. Date the active regime using per-stock row indices vs. global stream indices.
out = out.with_columns(
    began=pl.int_range(pl.len()).over("stock") - pl.col("run_mode"),
    began_in_stream=pl.int_range(pl.len()) - pl.col("run_mode"),
)
for stock, at in breaks.items():
    last = out.filter(pl.col("stock") == stock).tail(1).row(0, named=True)
    print(f"stock {stock}: break at row {at}, dated to row {last['began']} (stream count: {last['began_in_stream']})")
```

```text
stock A: break at row 600, dated to row 600 (stream count: 2599)
stock B: break at row 1300, dated to row 1301 (stream count: 3301)
```

Using each stock's own row counter places both breaks within one row of ground truth (`600` and `1301`), whereas subtracting `run_mode` from the global stream index misdates both.

## Key parameters

Configure regression break tests, residual drift detectors, correlation monitors, and changepoint tracking with these core parameters:

| parameter | default | effect |
|---|---|---|
| `emit_breaks` / `breaks_half_life` | `False` / model `half_life` | Emits `studentized_<t>`, `cusum_<t>`, `cusum_sq_<t>`, and `break_wald_<t>`; defaults to matching the model's decay memory. |
| `emit_drift` / `drift_kind` | `False` / `"page_hinkley"` | Emits boolean `drift_<t>` using `"page_hinkley"`, `"cusum"`, `"adwin"`, `"kswin"`, `"ddm"`, or `"eddm"`. |
| `drift_action` | `"flag"` | Flags drift without modifying state by default; set `"reset"` to clear model state when `drift_<t>` fires. |
| `kind` (on `corrchange`) | `"monitor"` | Chooses baseline stability check (`"monitor"`), live cycle monitoring (`"sequential"`), or sliding two-window permutation testing (`"window"`). |
| `boundary_gamma` / `alpha_adjust` (on `corrchange`) | `0` / `"bonferroni"` | Increases early sensitivity (`0` to `0.49`) in `"sequential"` mode and controls multi-pair family-wise error (`"bonferroni"` or `"holm"`). |
| `hazard_rows` / `hazard` (on `bocpd`) | `None` | Sets expected regime length in rows or clock units for posterior run-length tracking (`run_mode`, `p_change`). |

## Check that it worked

Run your configured detectors over a known-stable stretch and verify that flags match the baseline false-alarm rates in [Has it broken?](../DIAGNOSTICS.md#has-it-broken). When they do not:

| what you see | what it means | what to do |
|---|---|---|
| frequent `drift` flags on stable rows | residuals have heavy tails | measure tail kurtosis and increase `drift_threshold` ([Measure heavy tails](measure-heavy-tails.md)) |
| missed planted break on CUSUM alongside a gradient fit | the fit absorbs level shifts at its learning rate, muting residuals | read `break_wald`, which compares target and features directly |
| missed slope break on CUSUM | a slope flip on a zero-mean feature leaves residual mean near zero | read `break_wald` |
| false flags on a forward-looking target | overlapping windows correlate consecutive residuals | pass `horizon_rows=` (clocked) or `embargo=` (unclocked) so tests apply Newey-West adjustment ([Can its t be trusted?](../DIAGNOSTICS.md#can-its-t-be-trusted)) |
| excess `corrchange` flags on stable streams under `kind="sequential"` | baseline history is too short or heavy-tailed (`0.08` to `0.12` of cycles at 50 rows of `t_5` pairs) | increase `window_size` (or `window_rows`) so each baseline holds several hundred rows |
| null `corrchange` `flag` with `withheld_reason` equal to `scale_ratio_moved` | under `kind="monitor"`, one column's volatility shifted relative to the other inside the span, invalidating the null law | switch to `kind="window"`, where each window's correlations are scale-invariant |

To test whether a single mean or loss difference has a consistent non-zero sign, switch to `seqtest` in [Read a sequential test](read-a-sequential-test.md). For streams switching among recurring states, use `hmm` in [Keep HMM states on their regimes](keep-hmm-states-on-their-regimes.md).

## Next steps

Extend this workflow with related guides and references:

- [Choose a changepoint hazard](choose-a-changepoint-hazard.md) — tune `bocpd` hazards, priors, and outlier tempering with `grid_search`.
- [Test a detector on known truth](test-a-detector-on-known-truth.md) — benchmark false-alarm rates and detection latency on simulated streams.
- [Has it broken?](../DIAGNOSTICS.md#has-it-broken) — false-alarm rates and 200-stream detection latency across models.
- [`corrchange` and `bocpd` reference](../models/regimes.md#corrchange--has-the-correlation-structure-changed) — exact test statistics, critical values, and state bounds.
