<!-- kind: how-to -->
# Find the periods in a series

Discover which cycles exist in a time series (such as daily and weekly rhythms in hourly load) before choosing seasonal models or features. Use `spectral` to compute an exponentially weighted periodogram over a grid of periods to test, or switch to Lomb-Scargle when observations arrive at uneven timestamps.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipes (each recipe writes its own Parquet input).
- Your target series in a column ordered by its [clock](../GLOSSARY.md#time), either regularly spaced (one row per step) or paired with an uneven clock column.
- Familiarity with [`rheon.spec.spectral`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.spectral) parameters and its equations in [MODELS.md](../models/covariance-and-moments.md#spectral--how-strong-is-each-cycle).

## Scan a grid of periods

For every period in your grid, `spectral` maintains a running Fourier sum of the target and writes its power on each row. Without decay and with uniform `spacing`, its power matches SciPy's `periodogram` over all rows learned so far. True cycles stand out far above the median power across the grid, which measures the background noise floor.

1. **Pass the grid of periods to test in `periods`** in clock units (or rows without a clock), starting at `2 * spacing` and extending up to several times the longest expected cycle. A grid step of `0.5` units prevents peaks from slipping between grid points (up to `4,096` periods).
2. **Set `half_life=float("inf")`** to scan the full stream equally, or pass a finite half-life to track evolving cycles.
3. **Read `power_p<k>_<t>` on the final row**, where `k` indexes `periods`, and pair each period with its power.
4. **Extract local maxima sorted largest first** and compare each peak against the median power.

This recipe simulates `12` weeks of hourly load with a daily cycle (amplitude `0.8`), a weekly cycle (amplitude `0.5`), and unit-variance noise, scanning periods from `2` to `400` hours:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 12 weeks of hourly load: daily cycle (0.8), weekly cycle (0.5), and unit-variance noise.
rng = np.random.default_rng(25)
hours = np.arange(24 * 7 * 12, dtype=float)
cycles = 0.8 * np.sin(2 * np.pi * hours / 24) + 0.5 * np.sin(2 * np.pi * hours / 168 + 1.0)
pl.DataFrame({"load": cycles + rng.standard_normal(hours.size)}).write_parquet("load.parquet")

# Evaluate spectral power every 0.5 hours from 2 to 400 hours over the full series.
periods = [float(p) for p in np.arange(2.0, 400.0, 0.5)]
spec = rp.spec.spectral("s", targets=["load"], periods=periods, half_life=float("inf"))
last = pl.scan_parquet("load.parquet").rheon.fit_predict([spec]).collect()["s"][-1]

# Print the top four local power peaks alongside the median grid power.
def peaks(last, target):
    power = pl.DataFrame({"period": periods, "power": [last[f"power_p{k}_{target}"] for k in range(len(periods))]})
    is_peak = (pl.col("power") > pl.col("power").shift(1)) & (pl.col("power") > pl.col("power").shift(-1))
    print(f"median power {power['power'].median():.3g}")
    for period, p in power.filter(is_peak).sort("power", descending=True).head(4).iter_rows():
        print(f"period {period:g}: power {p:.3g}")

peaks(last, "load")
```

```text
median power 1.71
period 24: power 630
period 167.5: power 272
period 150: power 22.5
period 231: power 17.9
```

Both planted cycles emerge cleanly at `24` and `167.5` hours, exceeding the median power (`1.71`) by more than `100×`. The smaller peaks at `150` and `231` hours are spectral side lobes leaking from the weekly cycle (`12×` weaker).

## Scan a series read at uneven times

When readings arrive at irregular timestamps, use the Lomb-Scargle periodogram instead of a fixed-spacing DFT. For each period, it fits a sine and cosine directly on the raw timestamps by weighted least squares and reports the fraction of target variance explained (from `0` to `1`).

1. **Pass the timestamp column in `clock` alongside `gap_cap`.** Any gap exceeding `gap_cap` clears the running sums because phase continuity across the gap is lost.
2. **Set `method="lomb_scargle"`.** It accepts any finite period and omits `spacing` and `scaling`.
3. **Rank local peaks using the same `peaks` helper.** Each value now represents variance share explained by that cycle.

This recipe samples `1,400` observations of the same daily-and-weekly load at random exponential intervals averaging `1.5` hours:

```python
# Sample the same daily and weekly cycles at random exponential intervals (~1.5 hours apart).
t = np.cumsum(rng.exponential(1.5, 1_400))
cycles = 0.8 * np.sin(2 * np.pi * t / 24) + 0.5 * np.sin(2 * np.pi * t / 168 + 1.0)
pl.DataFrame({"hour": t, "load": cycles + rng.standard_normal(t.size)}).write_parquet("uneven.parquet")

# Compute Lomb-Scargle variance share directly on the uneven hour clock.
spec = rp.spec.spectral("s", targets=["load"], periods=periods, method="lomb_scargle",
                        clock="hour", gap_cap=48.0, half_life=float("inf"))
peaks(pl.scan_parquet("uneven.parquet").rheon.fit_predict([spec]).collect()["s"][-1], "load")
```

```text
median power 0.000905
period 24: power 0.21
period 168: power 0.0763
period 30: power 0.00886
period 45.5: power 0.00798
```

The daily cycle explains `21%` of total variance and the weekly cycle `7.6%`, matching the planted amplitudes (a sine of amplitude `0.8` has variance `0.32`, which is `22%` of the total `1.445` variance).

## Key parameters

Configure the period grid, uneven-time estimator, detrending, and memory horizon on `rp.spec.spectral` with these parameters:

| parameter | default | effect |
|---|---|---|
| `periods` | required | List of up to `4,096` candidate periods in clock units (or rows without a clock); must be at least `2 * spacing` under `"dft"`. |
| `method` | `"dft"` | `"dft"` runs an exponentially weighted Fourier periodogram for uniform spacing; `"lomb_scargle"` fits uneven timestamps and emits variance share in `[0, 1]`. |
| `spacing` | `1` | Sample spacing in clock units under `"dft"`, setting the Nyquist cutoff at `2 * spacing` (omitted for `"lomb_scargle"`). |
| `scaling` | `"density"` | Under `"dft"`, `"density"` matches SciPy's power spectral density and `"spectrum"` reports squared amplitude. |
| `detrend` | `True` | Subtracts the running weighted mean before scoring cycles so a non-zero baseline does not leak into long periods. |
| `window_size` | `None` | Restricts the periodogram to a hard clock window instead of decaying the full history (requires `half_life`). |

## Check the result

**Validate your grid by injecting a known synthetic sine wave** into a copy of your series and confirming `spectral` detects it at the exact period. **Always compare peaks against the grid's median power** rather than `0`, because noise contributes positive power at every frequency.

| what you see | what it means | what to do |
|---|---|---|
| a cluster of smaller peaks flanking a tall peak | spectral leakage (side lobes) spilling into adjacent periods | treat the tallest peak in the cluster as the true period |
| a peak at half or one-third of a strong period | a harmonic caused by a non-sinusoidal cycle shape (such as a sharp morning spike) | include extra harmonics when building seasonal features |
| `ValueError` saying a period is below twice `spacing` | the default DFT cannot resolve periods shorter than the Nyquist limit (`2 * spacing`) | start `periods` at `2 * spacing`, or switch to `method="lomb_scargle"` |
| all powers turn null after a long gap | a clock gap exceeded `gap_cap`, clearing the running sums | increase `gap_cap` if phase holds across the gap |
| long-period powers fluctuate wildly row by row | the stream contains too few complete cycles of that period | cap the periods you test at a small fraction of total stream length |

Once you have identified the cycle periods, switch to `sarima` or seasonal `holt` in [Forecast a seasonal series](forecast-a-seasonal-series.md) to predict the series directly, or build Fourier basis columns in [Make seasonal features](make-seasonal-features.md) for any linear model.

## Next steps

Extend this workflow with these related guides and references:

- [Forecast a seasonal series](forecast-a-seasonal-series.md) — model discovered cycles directly with `sarima` or seasonal `holt`.
- [Make seasonal features](make-seasonal-features.md) — turn known periods and harmonics into causal features for `ewridge` or `kalman`.
- [Find a cycle the residuals still hold](find-what-the-model-misses.md#find-a-cycle-the-residuals-still-hold) — run `spectral` on model residuals to spot unmodeled periodicity.
- [`spectral` reference](../models/covariance-and-moments.md#spectral--how-strong-is-each-cycle) and [output fields](../OUTPUTS.md#spectral) — exact DFT, Lomb-Scargle, and `power_p<k>_<t>` definitions.
