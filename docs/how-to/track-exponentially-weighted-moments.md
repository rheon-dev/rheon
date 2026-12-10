<!-- kind: how-to -->
# Track exponentially weighted moments

Compute arbitrary-order streaming moments, cumulants, cross-column co-moments, and lagged autocovariances or autocorrelations in one pass with `rp.spec.ewm_moments`. Read every term [out-of-sample](../explanation/out-of-sample.md) before each row is learned, with unbiased corrections through order 4, Kish delta-method standard errors, and optional hard windows.

## Prerequisites

Prepare the environment and decide which moment terms you want to monitor:

- rheon installed with Polars, plus NumPy to generate the synthetic example streams.
- One or more numeric columns named inside `terms` (you may omit `features`, which defaults to every column referenced by `terms`).
- A memory policy: `half_life` (or `lam`) for exponential decay, `window_rows` for a fixed row count, or `window_size` with a [clock](../GLOSSARY.md#time) column and `gap_cap` for a hard clock span.

## Track higher-order, cross-column, and lagged moments

`ewm_moments` uses Pébay's centered recurrence, preserving precision even when column means sit far from zero. Every entry in `terms` maps an output field name to a `{leg: power}` dictionary. Suffixing a leg with `@k` (such as `"ar@1"`) pairs the current row with the row `k` learned rows back (or `k` clock units back when a `clock` is set).

1. **Map each output name to its legs and integer powers in `terms`.** Combine univariate terms (`{"g": 3}`, `{"g": 4}`), cross-column terms (`{"g": 2, "y": 1}`), and lagged terms (`{"ar": 1, "ar@1": 1}`) in one spec.
2. **Choose `kind` globally or per term:** `"central"` (default, centered around the weighted mean), `"raw"` (around zero), `"standardized"` (skewness, non-excess kurtosis, co-skewness, or autocorrelation), or `"cumulant"` (single-leg cumulants).
3. **Set `bias` globally or per term.** `bias=False` applies Rimoldini's exact unbiased weighted corrections for orders 2 through 4; higher orders (up to order 1,000, or 500 with `emit_se=True`) take plug-in `bias=True`.
4. **Set `emit_se=True`** to add `se_<term>`, the Kish delta-method standard error for each term (tracking moments to twice each term's order).

This example simulates `g` from Gamma(4, 1) alongside a correlated column `y` and an AR(1) series `ar` (lag-1 autocorrelation `0.60`). True moments of `g` are variance `4.0`, raw second moment `20.0`, skewness `1.0`, kurtosis `4.5`, and fourth cumulant `24.0`:

<details>
<summary>Generate synthetic input data (<code>moments.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate Gamma(4, 1), a correlated column y, and an AR(1) series (phi = 0.6).
rng = np.random.default_rng(5)
n = 40_000
g = rng.gamma(4.0, 1.0, size=n)
y = 0.8 * g + rng.standard_normal(n)
e, ar = rng.standard_normal(n), np.zeros(n)
for t in range(1, n):
    ar[t] = 0.6 * ar[t - 1] + e[t]
pl.DataFrame({"g": g, "y": y, "ar": ar}).write_parquet("moments.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# 1 to 4. Request central, raw, standardized, cumulant, cross, and lagged terms with SEs.
spec = rp.spec.ewm_moments(
    "mom",
    terms={
        "var": {"g": 2},
        "raw2": {"g": 2},
        "skew": {"g": 3},
        "kurt": {"g": 4},
        "k4": {"g": 4},
        "coskew": {"g": 2, "y": 1},
        "ac1": {"ar": 1, "ar@1": 1},
    },
    kind={
        "var": "central",
        "raw2": "raw",
        "skew": "standardized",
        "kurt": "standardized",
        "k4": "cumulant",
        "coskew": "standardized",
        "ac1": "standardized",
    },
    bias={"var": False, "skew": False, "kurt": False, "k4": False},
    emit_se=True,
    half_life=10_000.0,
)
out = pl.scan_parquet("moments.parquet").rheon.fit_predict([spec]).collect()

# Read every final out-of-sample moment alongside its Kish delta-method standard error.
last = out["mom"].struct.unnest().row(-1, named=True)
for term in ("var", "raw2", "skew", "kurt", "k4", "coskew", "ac1"):
    print(f"{term:6}: {last[term]:7.3f}  (se {last[f'se_{term}']:.4f})")
```

```text
var   :   3.979  (se 0.0460)
raw2  :  19.861  (se 0.1304)
skew  :   0.995  (se 0.0230)
kurt  :   4.408  (se 0.1141)
k4    :  22.295  (se 2.0300)
coskew:   0.840  (se 0.0208)
ac1   :   0.593  (se 0.0041)
```

Every estimate sits close to its theoretical value (`var = 4.0`, `raw2 = 20.0`, `skew = 1.0`, `kurt = 4.5`, `k4 = 24.0`, `coskew = 0.848`, `ac1 = 0.600`). Note that `se_ac1` assumes independent rows and therefore understates uncertainty on a serially dependent AR(1) series.

## Compare exponential decay against a hard window

Exponential decay smoothly downweights old rows in constant memory, whereas a [hard window](../GLOSSARY.md#fitting-a-model) (`window_size` on a clock, or `window_rows` by row count) drops observations cleanly once they exit the window. `ewm_moments` merges exact block summaries inside hard windows instead of subtracting exiting rows, preventing catastrophic cancellation on high-order moments.

1. **Pass `clock` and `gap_cap`** whenever you use `window_size` (or clock-unit lags like `"x@5m"`).
2. **Pair `window_size` with `half_life=float("inf")`** for an equal-weighted sliding window, or with a finite `half_life` to decay rows inside the window.
3. **Compare both specs in one bank** to inspect adaptation speed versus sample variance after a distributional shift.

This example switches a zero-mean, unit-variance stream from standard normal (skewness `0`, kurtosis `3`) to standardized Gamma(2, 1) (skewness `1.41`, kurtosis `6`) at row 4,000, leaving mean and variance unchanged while higher moments jump:

```python
# Switch from N(0, 1) to zero-mean, unit-variance Gamma(2, 1) at row 4,000.
rng = np.random.default_rng(14)
n = 8_000
t = np.arange(n, dtype=float)
g_std = (rng.gamma(2.0, 1.0, 4_000) - 2.0) / np.sqrt(2.0)
x = np.concatenate([rng.standard_normal(4_000), g_std])
pl.DataFrame({"t": t, "x": x}).write_parquet("shift.parquet")

# 1 to 3. Run exponential decay beside a 500-unit hard window in one pass.
ew = rp.spec.ewm_moments(
    "ew", terms={"skew": {"x": 3}, "kurt": {"x": 4}},
    kind="standardized", bias=False, half_life=500.0, clock="t", gap_cap=10.0,
)
win = rp.spec.ewm_moments(
    "win", terms={"skew": {"x": 3}, "kurt": {"x": 4}},
    kind="standardized", bias=False, half_life=float("inf"), window_size=500.0, clock="t", gap_cap=10.0,
)
sout = pl.scan_parquet("shift.parquet").rheon.fit_predict([ew, win]).collect()

# Inspect both models before the shift, halfway through the window, at eviction, and at stream end.
for row in (3_999, 4_250, 4_500, 7_999):
    e_r, w_r = sout["ew"][row], sout["win"][row]
    print(
        f"row {row}: ew skew {e_r['skew']:+.2f}, kurt {e_r['kurt']:.2f} | "
        f"win skew {w_r['skew']:+.2f}, kurt {w_r['kurt']:.2f}"
    )
```

```text
row 3999: ew skew +0.04, kurt 2.95 | win skew +0.11, kurt 2.89
row 4250: ew skew +0.46, kurt 3.70 | win skew +0.73, kurt 4.13
row 4500: ew skew +0.62, kurt 3.65 | win skew +1.28, kurt 4.70
row 7999: ew skew +1.39, kurt 5.88 | win skew +1.37, kurt 5.74
```

Exactly 500 steps past the shift (row `4,500`), the hard window has evicted every pre-shift normal row and reads `skew +1.28`. Exponential decay (`half_life=500.0`) still carries half its weight from the old regime (`skew +0.62`). To compute one moment column directly inside a window query, call `rp.ops.ewm_moments` inside `.rheon.with_windows`.

## Key parameters

Control which moments are tracked, whether bias corrections and standard errors emit, and how state is bounded with these six parameters:

| parameter | default | effect |
|---|---|---|
| `terms` | required | Dict mapping output field names to `{leg: power}` dicts. Supports lags via `"col@k"` (rows without a clock; clock units or durations with a clock). |
| `kind` | `"central"` | Moment family: `"central"`, `"raw"`, `"standardized"`, or `"cumulant"` (single leg only). Pass one string or a per-term dict. |
| `bias` | `None` (Polars defaults) | `True` for plug-in weighted moments, `False` for unbiased Rimoldini corrections (orders 2–4 only). Default `None` makes order-2 central/cumulant unbiased and other orders plug-in. |
| `emit_se` | `False` | Adds `se_<term>` Kish delta-method standard errors under independent draws. Keeps internal moments up to twice each term's order. |
| `window_size` / `window_rows` | `None` | Restricts moments to a hard clock window (`(t - window_size, t]`, needs `clock`) or the latest `window_rows` learned rows. Mutually exclusive. |
| `lag_tolerance` | `None` (lag's own length) | Maximum distance before `t - k` allowed when pairing a clocked lag `"col@k"`. Needs `clock`. |
| `max_state_bytes` | `262144` (256 KiB) | Per-group cap covering moment arrays, lag buffers, and hard-window rings. Increase it for large windows or high-order joint terms. |

## Check the result

Verify `ewm_moments` on a known distribution (such as Gamma or standard normal) against analytical moments or `scipy.stats.skew` and `kurtosis`, and remember that standardized fourth moments report raw kurtosis (`3.0` for normal, not excess `0.0`).

| what you see | what it means | what to do |
|---|---|---|
| `ValueError` naming `bias=False` and order | Exact unbiased weighted corrections cover orders 2 through 4 only | Pass a per-term `bias` dict with `True` on terms of order 5 or higher |
| `ValueError` naming `cumulant` | Cumulants are defined for a single leg only | Switch multi-leg terms to `"central"` or `"standardized"` via a per-term `kind` dict |
| `se_<term>` looks too narrow on autocorrelated series | Kish delta-method SEs assume independent rows (too small by `sqrt((1 + φ) / (1 - φ))` on AR(1)) | Inflate SEs for serial correlation or evaluate block-to-block spread |
| Lagged term is null after a feed gap | A clock break past `gap_cap` cleared the lag buffer, or no prior row sat within `lag_tolerance` | Wait for the lag span to refill, or widen `lag_tolerance` if sparse ticks are valid |
| Term is null on early rows despite `min_weight=0` | Unbiased denominators need more than one row of weight, and standardized terms need non-zero spread | Filter out early nulls or set `min_weight` above warm-up |
| Warning or error naming `max_state_bytes` | High-order cross terms (doubled under `emit_se=True`) or a wide hard window exceeded 256 KiB | Increase `max_state_bytes`, drop `emit_se`, or split unrelated columns into separate specs |

Switch to [`ew_cov`](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) for full pairwise covariance matrices, correlations, or Mahalanobis distances, or to `dist_fit` in [Fit a distribution to a target](fit-a-distribution-to-a-target.md) for parametric tail quantiles and expected shortfall.

## Next steps

Extend this workflow with these related guides and references:

- [`ewm_moments` reference](../models/covariance-and-moments.md#ewm_moments--moments-to-any-order-lagged-or-not) — Pébay's centered recurrence, unbiased formulas, and reference parity checks.
- [Output fields for `ewm_moments`](../OUTPUTS.md#ewm_moments) — exact field dtypes and null conditions for terms and `se_<term>`.
- [Measure heavy tails](measure-heavy-tails.md) — calibrate drift thresholds from residual kurtosis and compare tail models.
- [Forget rows past a window](forget-rows-past-a-window.md) — tune hard-window memory and compare clock windows across models.
