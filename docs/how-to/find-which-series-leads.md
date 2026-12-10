<!-- kind: how-to -->
# Find which series leads

Detect lead–lag relationships across stream columns—whether one series moves ahead of another and by how many rows—using `ew_cov`'s lagged correlations.

## Prerequisites

Prepare the environment and input stream before measuring lagged correlations:

- rheon installed with Polars, plus NumPy to generate the example data.
- A stream with two or more numeric [features](../GLOSSARY.md#the-model-bank-and-what-it-reads) passed to [`ew_cov`](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments), ordered by time within each [group](../GLOSSARY.md#the-model-bank-and-what-it-reads). For asynchronous series that tick independently, align them onto a shared refresh grid prior to fitting ([Align series that tick at their own times](align-series-that-tick-at-their-own-times.md)).
- A [half-life](../GLOSSARY.md#time), or `half_life=float("inf")` to weigh all rows equally ([Time and decay](../explanation/time-and-decay.md)).
- A list of positive integer row lags to test.

## Read the lagged correlations

Lagged correlation matrices are asymmetric because `a` leading `b` differs from `b` leading `a`. `ew_cov` therefore writes one field per lag and *ordered* pair: `lag_corr_l<l>_<a>_<b>` correlates `a` on the current row with `b` from `l` learned rows back. A peak in `lag_corr_l<l>_<a>_<b>` means `b` leads `a` by `l` rows. Both deviations are centered against the running mean prior to the current row ([`ew_cov`](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments)).

1. **Pass an increasing list of positive integers in `lags`.** Each lag counts rows learned within the group rather than [clock units](../GLOSSARY.md#time). Large lag lists count against `max_state_bytes`.
2. **Include `"lag_corr"` in `stats`.** Each lag adds `k²` fields for `k` columns—every ordered pair `lag_corr_l<l>_<a>_<b>`, including each column's autocorrelation `lag_corr_l<l>_<a>_<a>`.
3. **Chain `rheon.fit_predict([mv])` onto the query** to attach the output column `mv`.
4. **Expand the fields with Polars' `unnest("mv")`.**
5. **Run the query with `collect()`** so every `lag_corr_*` field becomes a regular column.
6. **Compare both directions across lags.** Check where `lag_corr_l<l>_<a>_<b>` peaks (meaning `b` leads `a`) alongside `lag_corr_l<l>_<b>_<a>` (meaning `a` leads `b`).

This example creates a series `follow` that echoes `lead` three rows after with noise, giving a true correlation of 0.8 at lag 3 and 0.0 on the same row. It tests lags 1 through 5 in both directions:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Create a series follow that echoes lead 3 rows after (true lag-3 correlation 0.8, lag-0 correlation 0.0).
rng = np.random.default_rng(9)
n = 5_000
lead = rng.standard_normal(n + 3)
follow = 0.8 * lead[:-3] + 0.6 * rng.standard_normal(n)
pl.DataFrame({"lead": lead[3:], "follow": follow}).write_parquet("leadlag.parquet")

# Fit contemporaneous and lagged correlations and inspect the final row.
mv = rp.spec.ew_cov(
    "mv", features=["lead", "follow"], half_life=float("inf"),
    lags=[1, 2, 3, 4, 5],              # 1. row lags to measure
    stats=["corr", "lag_corr"],        # 2. emit same-row and lagged correlations
)
last = pl.scan_parquet("leadlag.parquet").rheon.fit_predict([mv]).unnest("mv").collect().row(-1, named=True)   # 3 to 5. run and unnest
# 6. Print same-row correlation and both directions at each lag.
print(f"on the same row: {last['corr_lead_follow']:+.2f}")
for lag in [1, 2, 3, 4, 5]:
    print(f"lag {lag}: follow with lead {lag} rows back {last[f'lag_corr_l{lag}_follow_lead']:+.2f}, "
          f"lead with follow {lag} rows back {last[f'lag_corr_l{lag}_lead_follow']:+.2f}")
```

```text
on the same row: +0.00
lag 1: follow with lead 1 rows back +0.01, lead with follow 1 rows back -0.02
lag 2: follow with lead 2 rows back -0.00, lead with follow 2 rows back +0.01
lag 3: follow with lead 3 rows back +0.80, lead with follow 3 rows back +0.02
lag 4: follow with lead 4 rows back +0.00, lead with follow 4 rows back +0.00
lag 5: follow with lead 5 rows back -0.00, lead with follow 5 rows back -0.00
```

`lag_corr_l3_follow_lead` recovers the planted `+0.80` while the reverse direction stays near zero, confirming `lead` leads `follow` by three rows. Contemporaneous `corr` alone reads `+0.00` and misses the relationship completely.

## Key parameters

Configure lagged cross-correlations, warm-up floors, and ring-buffer memory with these `ew_cov` parameters:

| parameter | default | effect |
|---|---|---|
| `lags` | `None` | Strictly increasing list of positive integer row lags across ordered pairs; refused beside `window_size`. |
| `stats` | `["mean", "std", "corr"]` | Include `"lag_corr"` (and `"corr"` for lag-0 comparison) to emit `lag_corr_l<l>_<a>_<b>` fields. |
| `half_life` | required (or `lam`) | Exponential decay in rows or clock units (`float("inf")` weights every row equally). |
| `min_weight` | `len(features) + 1` | Minimum `weight_sum` before lagged correlations emit; earlier rows stay null during warm-up. |
| `gap_cap` | required with `clock` | Clock-break threshold past which the lag ring buffer resets so lagged pairs never bridge gaps. |
| `max_state_bytes` | `262144` (256 KiB) | Per-group cap covering covariance state and lag rings; increase it for many columns or deep lags. |

## Check that it worked

**A genuine lead appears as a distinct peak at one lag in one direction.** In the recipe, `lag_corr_l3_follow_lead` stands cleanly apart from every other lag and from `lag_corr_l3_lead_follow`. Each column's own autocorrelation appears alongside cross-lags in `lag_corr_l<l>_<a>_<a>`.

| what you see | what it means | what to do |
|---|---|---|
| `lag_corr_*` null on early rows | `ew_cov` is still in [warm-up](../GLOSSARY.md#warm-up-and-readiness) until `weight_sum` reaches `min_weight` (number of features plus one by default) | evaluate rows after warm-up |
| `lag_corr_l<l>_*` reads `0.0` instead of null on early rows | fewer than `l + 1` rows have been learned in the group, so no lagged pair exists yet | read rows after the longest lag has filled |
| `lag_corr_*` fades toward `0` for `l` rows after a gap or session change | a [clock break](../GLOSSARY.md#time)—a step capped by `gap_cap` or a session boundary—clears the lag ring buffer because `l` rows back no longer means `l` consecutive steps | expected; wait `l` learned rows after each clock break for the buffer to refill |
| `ValueError` naming `lags` and `window_size` | lagged moments cannot pair with a [hard window](../GLOSSARY.md#fitting-a-model) | drop `window_size` |

To test formal Granger causality and multi-step impulse responses jointly across series, switch to `vector_ar` in [Forecast several series together](forecast-several-series-together.md); for clock-unit lags (such as `"col@5m"`) or higher-order lagged moments, use `ewm_moments` in [Track exponentially weighted moments](track-exponentially-weighted-moments.md).

## Next steps

Extend this workflow with these related guides and references:

- [Align series that tick at their own times](align-series-that-tick-at-their-own-times.md) — sample asynchronous streams onto a shared refresh grid before computing lagged correlations.
- [Forecast several series together](forecast-several-series-together.md) — run joint `vector_ar` models with online Granger tests and impulse-response tables.
- [Track exponentially weighted moments](track-exponentially-weighted-moments.md) — compute lagged moments indexed by clock span with `ewm_moments`.
- [`ew_cov` reference](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) and [Output fields for `ew_cov`](../OUTPUTS.md#ew_cov) — full lag equations, bias rules, and output schemas.
