<!-- kind: how-to -->
# Find what a model misses

Use this guide when a linear model leaves predictable structure in its residuals — an omitted lag, feature-dependent or clustered variance, curvature, or an unmodeled seasonal cycle. You will run online specification tests, identify which pattern fired, add the missing feature in Polars, and scan residuals for remaining periodic cycles with `spectral`.

## Prerequisites

Before running these steps, make sure you have:

- rheon installed with Polars, plus NumPy for generating the example streams.
- A linear [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) such as `ewridge` that supports `emit_specification`, `emit_arch_lm`, `emit_white`, and `emit_autocorr` ([What each costs, and which models take it](../DIAGNOSTICS.md#what-each-costs-and-which-models-take-it)).
- For a forward-looking [target](../GLOSSARY.md#the-model-bank-and-what-it-reads): `horizon_rows=` (clocked) or `embargo=` (unclocked) so `ljung_box` tests lags beyond the overlap horizon and `breusch_pagan` / `ramsey_reset` use Newey-West variance ([Can its t be trusted?](../DIAGNOSTICS.md#can-its-t-be-trusted)).

## Run the specification tests

When a model captures the signal completely, its [out-of-sample](../explanation/out-of-sample.md) [residuals](../GLOSSARY.md#fitting-a-model) behave like white noise: no autocorrelation, no feature-driven variance, and no curvature. Each specification test targets one specific departure from white noise ([What is it missing?](../DIAGNOSTICS.md#what-is-it-missing)).

1. **Enable `emit_specification=True` on the spec.** Each row gains `ljung_box_<t>`, `breusch_pagan_<t>`, and `ramsey_reset_<t>` per target `<t>`, evaluated at `specification_half_life` (defaulting to the model's half-life).
2. **Run the query and read from row 6,000 onward.** Specification tests start folding rows once the model reaches 95% of steady state (about 4.3 half-lives: row 4,334 at a half-life of 1,000 rows).
3. **Compare each statistic's median against its 5% critical value:** `18.3` for `ljung_box` (10 default lags), `chi2(k)` for `breusch_pagan` with `k` features (`5.99` for two), and `5.99` for `ramsey_reset`.
4. **Add the missing feature in Polars before the bank** and re-run the tests to verify the fix.

This script plants one fault in each of three streams (autocorrelated noise, feature-dependent spread, and quadratic curvature), repairs the lag and curvature in Polars, and compares medians over rows 6,000 to 9,999:

<details>
<summary>Generate synthetic input data (<code>missing.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate a clean stream plus three streams with one planted misspecification each.
rng = np.random.default_rng(5)
n = 10_000
x0, x1, e = rng.standard_normal((3, n))
ar = np.zeros(n)  # AR(1) residual process with phi = 0.4
for i in range(1, n):
    ar[i] = 0.4 * ar[i - 1] + e[i]
base = 1.0 * x0 + 0.5 * x1
# Write clean, missing-lag, heteroskedastic-spread, and quadratic-curvature targets.
pl.DataFrame(
    {
        "x0": x0,
        "x1": x1,
        "y_clean": base + e,
        "y_lag": base + ar,  # omitted lag structure
        "y_spread": base + e * np.exp(0.5 * x0),  # variance scaling with x0
        "y_curve": base + 0.3 * x0**2 + e,  # omitted quadratic term in x0
    }
).write_parquet("missing.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

missing = pl.scan_parquet("missing.parquet").with_columns(
    # Step 4 remedies built lazily in Polars: lagged target/features and squared x0.
    y_lag_prev=pl.col("y_lag").shift(1),
    x0_prev=pl.col("x0").shift(1),
    x1_prev=pl.col("x1").shift(1),
    x0_sq=pl.col("x0") ** 2,
)


# 1. Build a ridge spec with all three specification tests enabled.
def spec(name, target, features):
    return rp.spec.ewridge(
        name, targets=[target], features=features, half_life=1_000.0,
        emit_specification=True,  # ljung_box (10 lags), breusch_pagan, and ramsey_reset
    )


specs = [
    spec("clean", "y_clean", ["x0", "x1"]),
    spec("lag", "y_lag", ["x0", "x1"]),
    spec("spread", "y_spread", ["x0", "x1"]),
    spec("curve", "y_curve", ["x0", "x1"]),
    spec("lag_fixed", "y_lag", ["x0", "x1", "y_lag_prev", "x0_prev", "x1_prev"]),
    spec("curve_fixed", "y_curve", ["x0", "x1", "x0_sq"]),
]
# 2. Run all six specs lazily and slice past row 6,000.
out = missing.rheon.fit_predict(specs).slice(6_000).collect()

# 3. Print median statistics (null medians: chi2(10)=9.3; chi2(2)=1.4, chi2(3)=2.4, chi2(5)=4.4).
print(f"{'spec':12} {'ljung_box':>10} {'breusch_pagan':>14} {'ramsey_reset':>12}")
for s in specs:
    name, y = s["name"], s["targets"][0]
    medians = out.select(pl.col(name).struct.unnest()).select(
        pl.col(f"ljung_box_{y}").median(),
        pl.col(f"breusch_pagan_{y}").median(),
        pl.col(f"ramsey_reset_{y}").median(),
    )
    print(f"{name:12} " + " ".join(f"{v:>{w}.1f}" for v, w in zip(medians.row(0), (10, 14, 12))))
```

```text
spec          ljung_box  breusch_pagan ramsey_reset
clean               8.0            1.0          0.7
lag               447.7            2.5          0.5
spread              4.9          337.6          1.8
curve               8.5            0.8        261.5
lag_fixed           8.0            3.0          1.0
curve_fixed         8.0            1.7          1.1
```

`clean` reads `8.0`, `1.0`, and `0.7` — all well below their 5% thresholds (`18.3`, `5.99`, and `5.99`). Each planted fault spikes only its matching test by more than 50× (`447.7` on `ljung_box`, `337.6` on `breusch_pagan`, `261.5` on `ramsey_reset`). Adding `shift(1)` lags drops `ljung_box` back to `8.0` (with `breusch_pagan` at `3.0`, below `chi2(5)`'s `11.07`), and adding `x0²` brings `ramsey_reset` down to `1.1`. Heteroskedastic spread is a noise property rather than a missing mean feature.

## Fix what a test finds

Choose your action based on which test fired:

| test that fires | what is missing | what to do |
|---|---|---|
| `ljung_box` | omitted lag in residuals, or a half-life too long for a shifting relationship | add lagged features via Polars `.shift()` before the bank, or shorten `half_life`; set `emit_autocorr=True` to read `autocorr_<t>` at `resid_autocorr_lag` (default `1`, near `0` when clean) |
| `ramsey_reset` | nonlinear curvature | add squares, interactions, or splines in Polars `with_columns` before the bank |
| `breusch_pagan` or `white` | residual spread varies with features | keep the coefficients, turn on `emit_robust_se=True` and read `se_coef_hc0` in place of `se_coef` on `ewridge`/`rls` ([Check a coefficient's standard error](check-standard-errors.md)), or pass inverse-variance row weights via `weight=` |
| `arch_lm` | volatility clustering in time | keep the mean fit and forecast conditional variance with [`garch`](../models/volatility-and-distributions.md#garch--how-large-will-the-next-return-be) |

## Test the spread for clusters and squares

`breusch_pagan` detects only linear dependence of squared residuals on features. Two companion tests catch the patterns it misses. Engle's ARCH LM test (`arch_lm_<t>`) regresses each squared residual on past squared residuals to flag volatility clustering. White's test (`white_<t>`) regresses squared residuals on features, their squares, and cross-products to catch symmetric U-shaped variance.

1. **Enable `emit_arch_lm=True`, `emit_white=True`, or both.** Both share `specification_half_life` with `emit_specification`.
2. **Adjust `arch_lm_lags` (default `10`) or `white_interaction_terms=False`** (to omit cross-products on wide feature sets).
3. **Compare medians against 5% critical values:** `18.3` for `arch_lm` at 10 lags, and `chi2(d − 1)` for `white` across `d` terms including the constant. With two features, their squares, and their product, `d − 1` is 5 and the 5% cutoff is `11.07`.

This script plants ARCH volatility clustering and symmetric quadratic spread (`0.2 + x0²`), then evaluates all four tests:

<details>
<summary>Generate synthetic input data (<code>spread.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate clean, ARCH-clustered, and quadratic-variance streams.
rng = np.random.default_rng(6)
n = 10_000
x0, x1, e = rng.standard_normal((3, n))
arch = np.zeros(n)  # ARCH(1) variance: 0.2 + 0.7 * prev_shock^2
for i in range(1, n):
    arch[i] = np.sqrt(0.2 + 0.7 * arch[i - 1] ** 2) * e[i]
base = 1.0 * x0 + 0.5 * x1
pl.DataFrame(
    {
        "x0": x0,
        "x1": x1,
        "y_clean": base + e,
        "y_cluster": base + arch,  # volatility clustering over time
        "y_square": base + e * np.sqrt(0.2 + x0**2),  # symmetric variance growing with x0^2
    }
).write_parquet("spread.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1 and 2. Enable specification tests alongside ARCH LM (10 lags) and White's test.
def spread_spec(name, target):
    return rp.spec.ewridge(
        name, targets=[target], features=["x0", "x1"], half_life=1_000.0,
        emit_specification=True, emit_arch_lm=True, emit_white=True,
    )


spread_specs = [spread_spec(k, f"y_{k}") for k in ("clean", "cluster", "square")]
out = pl.scan_parquet("spread.parquet").rheon.fit_predict(spread_specs).slice(6_000).collect()

# 3. Print median statistics past row 6,000.
tests = ["ljung_box", "breusch_pagan", "arch_lm", "white"]
print(f"{'spec':8} " + " ".join(f"{t:>13}" for t in tests))
for s in spread_specs:
    name, y = s["name"], s["targets"][0]
    medians = out.select(pl.col(name).struct.unnest()).select(pl.col(f"{t}_{y}").median() for t in tests)
    print(f"{name:8} " + " ".join(f"{v:>13.1f}" for v in medians.row(0)))
```

```text
spec         ljung_box breusch_pagan       arch_lm         white
clean             13.3           2.0           7.4           6.7
cluster           23.7           2.3         705.3           5.1
square            10.4           3.4           3.7         555.2
```

Every test stays quiet on `clean`. `cluster` drives `arch_lm` to `705.3` (nearly 40× its `18.3` cutoff) while `breusch_pagan` and `white` stay quiet; `ljung_box` creeps to `23.7` because volatility bursts inflate sample autocorrelations even without a mean lag. `square` spikes `white` to `555.2` while `breusch_pagan` stays at `3.4` (below `5.99`), since a straight line in `x0` misses a symmetric function equal at `−x0` and `x0`.

## Find a cycle the residuals still hold

Unmodeled seasonality — such as a 24-hour rhythm in hourly data — leaks straight into residuals. `spectral` estimates power at chosen periods via an exponentially weighted Fourier transform along the clock (matching SciPy's `periodogram` on evenly spaced rows without decay). Any period standing far above the rest is a candidate for `rp.ops.fourier` features ([Make seasonal features](make-seasonal-features.md); see [Find the periods in a series](find-the-periods-in-a-series.md) for running `spectral` directly on a raw series).

1. **Extract the residual column** with `pl.col(spec).struct.field("resid_<t>")`.
2. **Chain a second `.rheon.fit_predict` with a `spectral` spec** listing candidate `periods` in clock units.
3. **Inspect `power_p<k>_<t>` on the final row** for the `k`-th period.

This script fits a ridge missing a 24-hour cycle, then checks residual spectral power at 24, 168, and 12 hours:

```python
# Generate 5,000 hourly rows with an unmodeled 24-hour sine wave; ridge uses only x0.
rng = np.random.default_rng(21)
n = 5_000
hour = np.arange(n, dtype=float)
x0 = rng.standard_normal(n)
y = x0 + np.sin(2 * np.pi * hour / 24) + rng.standard_normal(n)
pl.DataFrame({"hour": hour, "x0": x0, "y": y}).write_parquet("hourly.parquet")

# 1 and 2. Stream residuals from the ridge directly into a spectral power estimator.
ridge = rp.spec.ewridge("ridge", targets=["y"], features=["x0"], clock="hour", gap_cap=5.0, half_life=500.0)
cycles = rp.spec.spectral("cycles", targets=["resid"], periods=[24.0, 168.0, 12.0], clock="hour", gap_cap=5.0, half_life=1_000.0)
out = (
    pl.scan_parquet("hourly.parquet")
    .rheon.fit_predict([ridge])
    .with_columns(resid=pl.col("ridge").struct.field("resid_y"))
    .rheon.fit_predict([cycles])
    .collect()
)
# 3. Print final spectral power at daily (24 h), weekly (168 h), and half-day (12 h) periods.
last = out["cycles"].struct.unnest().row(-1, named=True)
for k, period in enumerate([24, 168, 12]):
    print(f"period {period:>3} hours: power {last[f'power_p{k}_resid']:.1f}")
```

```text
period  24 hours: power 1356.2
period 168 hours: power 1.2
period  12 hours: power 0.4
```

Power at 24 hours stands more than a thousand times higher than at 168 or 12 hours, isolating the missing daily cycle immediately.

## Key parameters

Control residual autocorrelation, heteroskedasticity, curvature, and forward-horizon overlap tests with these six spec parameter groups:

| parameter | default | effect |
|---|---|---|
| `emit_specification` | `False` | Emit `ljung_box_<t>`, `breusch_pagan_<t>`, and `ramsey_reset_<t>` once the fit reaches 95% of steady state. |
| `specification_half_life` | `half_life` | Decay memory shared by specification, ARCH LM, and White tests; pass `float("inf")` to accumulate over the full stream. |
| `ljung_box_lags`, `arch_lm_lags` | `10`, `10` | Lag counts tested for residual autocorrelation (`emit_specification=True`) and volatility clustering (`emit_arch_lm=True`). |
| `emit_white`, `white_interaction_terms` | `False`, `True` | Test squared residuals against features, squares, and cross-products; set `white_interaction_terms=False` on wide specs. |
| `emit_autocorr`, `resid_autocorr_lag` | `False`, `1` | Emit signed residual autocorrelation `autocorr_<t>` at a chosen lag without running the full Ljung-Box bundle. |
| `horizon_rows` / `embargo` | `None` | Shift `ljung_box` lags past the forward-target overlap horizon and enable Newey-West variance in `breusch_pagan` and `ramsey_reset`. |

## Check that it worked

Re-run the specification tests after adding your features, as `lag_fixed` and `curve_fixed` do. Every median should fall back below its 5% cutoff near `clean` (expect 2.0% to 7.0% of individual rows to cross the 5% level even on clean streams). If a statistic remains high:

| what you see | what it means | what to do |
|---|---|---|
| high `ljung_box` on a forward-looking target | overlapping targets correlate nearby residuals | pass `horizon_rows=` or `embargo=` so lags start past the overlap horizon |
| quiet `breusch_pagan` despite suspected feature-dependent spread | variance depends symmetrically on a feature (such as `\|x0\|`) | enable `emit_white=True`, whose quadratic terms detect `x0²` |
| quiet `ramsey_reset` despite suspected curvature | curvature lives in a feature with small linear weight in `pred` | add the feature's square directly as in `curve_fixed` |

When residual tests stay quiet yet predictions are systematically too small or too large, check online calibration ([Check the scale of a model's predictions](check-the-scale.md)); when slopes shift abruptly rather than missing a static feature, monitor structural breaks ([Detect a break](detect-a-break.md)).

## Next steps

Extend this workflow with related guides and references:

- [Make seasonal features](make-seasonal-features.md) — add `rp.ops.fourier` harmonics once `spectral` isolates a missing cycle.
- [Check a coefficient's standard error](check-standard-errors.md) — switch to HC0/HC2 or HAC standard errors when `breusch_pagan` or `white` fires.
- [Forecast a return's variance](forecast-a-returns-variance.md) — model conditional volatility with `garch` when `arch_lm` fires.
- [What is it missing?](../DIAGNOSTICS.md#what-is-it-missing) — formulas, degrees of freedom, and critical values for every specification test.
