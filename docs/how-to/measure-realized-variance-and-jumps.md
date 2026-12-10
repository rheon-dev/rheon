<!-- kind: how-to -->
# Measure realized variance and jumps

Compute daily (or moving-window) realized variance from intraday returns, separate continuous diffusion variance from price jumps, and flag individual jump rows online. Use `realized` for standard realized variance, bipower variation, and jump tests (Barndorff-Nielsen–Shephard and Lee–Mykland), and use `power_variation` for custom power sums and noise-robust realized kernels.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipes (each recipe writes its own Parquet input).
- A column of evenly spaced intraday log returns in [clock](../GLOSSARY.md#time) order, paired with a [session](../GLOSSARY.md#time) column identifying each trading day (or a window setting).
- Familiarity with [`rp.spec.realized`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.realized) and [`rp.spec.power_variation`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.power_variation), plus their formulas and literature references in [MODELS.md](../models/volatility-and-distributions.md#realized--how-much-did-it-move-and-did-it-jump).

## Measure each day's variance and flag its jumps

`realized` accumulates intraday return sums strictly from rows prior to each row. Realized variance `rv_<t>` sums squared returns and absorbs jumps in full, whereas bipower variation `bv_<t>` sums scaled products of adjacent absolute returns and isolates continuous variance even when a large jump occurs.

1. **Pass the intraday return column in `targets`.**
2. **Set `session` and `session_gap="reset"`** to reset running sums at the start of every trading day. For a trailing window instead of daily resets, set `window_rows` or `window_size`.
3. **Pass `half_life=float("inf")`** so every return within the day carries equal weight.
4. **Set `lm_window_rows` to enable Lee–Mykland per-row jump detection**, testing each return against local volatility estimated from the preceding `lm_window_rows` returns (at significance level `lm_alpha`, `0.01` by default).
5. **Run the query.** Read end-of-day `rv_<t>`, `bv_<t>`, and `bns_<t>` (the Barndorff-Nielsen–Shephard standardized jump test, distributed standard normal on calm days) on each day's final row, and read `lm_jump_<t>` on every row.

This recipe simulates `60` days of `390` one-minute returns with random daily variances in `[0.5, 2.0]` and plants a single jump of size `1` on ten randomly chosen days:

<details>
<summary>Generate synthetic input data (<code>minutes.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 60 days of 390 one-minute returns with random daily variances and 10 single-row jumps of size 1.
rng = np.random.default_rng(5)
days, m = 60, 390
day_var = rng.uniform(0.5, 2.0, days)
ret = np.concatenate([np.sqrt(day_var[d] / m) * rng.standard_normal(m) for d in range(days)])
jump_days = rng.choice(days, 10, replace=False)
jump_rows = np.array([d * m + rng.integers(50, 340) for d in jump_days])
ret[jump_rows] += np.sign(rng.standard_normal(10))
pl.DataFrame({"day": np.repeat(np.arange(days), m), "ret": ret}).write_parquet("minutes.parquet")
```

</details>

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Accumulate daily realized measures and run Lee-Mykland jump detection over a 60-return local window.
spec = rp.spec.realized(
    "rv", targets=["ret"], session="day", session_gap="reset", half_life=float("inf"), lm_window_rows=60,
)
out = pl.scan_parquet("minutes.parquet").rheon.fit_predict([spec]).collect().with_row_index("row")
fields = out.select("row", "day", pl.col("rv").struct.unnest())

# Compare end-of-day rv, bv, and BNS test across calm vs. jump days, plus Lee-Mykland hit count.
last = fields.group_by("day", maintain_order=True).last().with_columns(
    true_var=pl.Series(day_var * (m - 1) / m), jumped=pl.Series(np.isin(np.arange(days), jump_days)),
)
print(last.group_by("jumped").agg(
    (pl.col("rv_ret") / pl.col("true_var")).mean().alias("rv / truth"),
    (pl.col("bv_ret") / pl.col("true_var")).mean().alias("bv / truth"),
    (pl.col("bns_ret") > 2.33).mean().alias("share with bns past 2.33"),
).sort("jumped"))
flagged = fields.filter(pl.col("lm_jump_ret"))["row"].to_numpy()
print(f"lm_jump: {len(flagged)} rows flagged, {np.isin(jump_rows, flagged).sum()} of the 10 planted jumps among them")
```

```text
shape: (2, 4)
┌────────┬────────────┬────────────┬──────────────────────────┐
│ jumped ┆ rv / truth ┆ bv / truth ┆ share with bns past 2.33 │
│ ---    ┆ ---        ┆ ---        ┆ ---                      │
│ bool   ┆ f64        ┆ f64        ┆ f64                      │
╞════════╪════════════╪════════════╪══════════════════════════╡
│ false  ┆ 1.009928   ┆ 1.006181   ┆ 0.02                     │
│ true   ┆ 1.754538   ┆ 1.151089   ┆ 1.0                      │
└────────┴────────────┴────────────┴──────────────────────────┘
lm_jump: 10 rows flagged, 10 of the 10 planted jumps among them
```

On calm days, both `rv_<t>` and `bv_<t>` average `1.01×` true variance. On jump days, `rv_<t>` inflates by `75%` from the squared jump while `bv_<t>` stays within `15%` of the continuous variance. Meanwhile `bns_<t>` clears the `1%` threshold (`2.33`) on `100%` of jump days (and `1` of `50` calm days), and `lm_jump_<t>` pinpoints all `10` planted jump rows with zero false positives.

## Measure the variance under noise in the prices

High-frequency quoted prices contain microstructure noise (such as bid-ask bounce) that introduces negative first-order autocorrelation into observed returns. Summing raw squared returns compounds `2 * m * σ²_noise` into an upward bias that grows with sampling frequency. A realized kernel sums weighted autocovariances across adjacent lags so those negative cross-terms cancel the noise bias.

1. **Define named terms in `power_variation(..., terms=...)`.** Pass `{"powers": [2]}` for standard realized variance and `{"kernel": "parzen", "bandwidth": 30}` for a Parzen realized kernel over `30` lags.
2. **Read each term from `<term>_<t>`** on each session's final row.

This recipe adds independent log-price microstructure noise (standard deviation `0.02`) across `60` days and compares raw realized variance against a 30-lag Parzen realized kernel:

```python
# Simulate 60 days of 390 returns contaminated by log-price microstructure noise (std 0.02).
rng = np.random.default_rng(6)
day_var = rng.uniform(0.5, 2.0, days)
true_ret = np.concatenate([np.sqrt(day_var[d] / m) * rng.standard_normal(m) for d in range(days)])
noise = 0.02 * rng.standard_normal(days * m)
pl.DataFrame({"day": np.repeat(np.arange(days), m), "ret": true_ret + np.diff(noise, prepend=0.0)}).write_parquet("noisy.parquet")

# Compute standard realized variance alongside a 30-lag Parzen realized kernel.
terms = {"rv": {"powers": [2]}, "rk": {"kernel": "parzen", "bandwidth": 30}}
spec = rp.spec.power_variation("pv", targets=["ret"], terms=terms, session="day", session_gap="reset", half_life=float("inf"))
out = pl.scan_parquet("noisy.parquet").rheon.fit_predict([spec]).collect()

# Compare each estimator's mean ratio and cross-day spread against true daily variance.
last = out.select("day", pl.col("pv").struct.unnest()).group_by("day", maintain_order=True).last()
ratio = {term: last[f"{term}_ret"] / pl.Series(day_var * (m - 1) / m) for term in terms}
for term, r in ratio.items():
    print(f"{term}: mean over the truth {r.mean():.2f}, its spread across days {r.std():.2f}")
```

```text
rv: mean over the truth 1.30, its spread across days 0.15
rk: mean over the truth 1.00, its spread across days 0.31
```

Raw `rv` overstates true variance by `30%` on average (adding `2 * 390 * 0.02² = 0.31` to a mean variance near `1.25`). The Parzen kernel removes that bias completely (`1.00` mean ratio), trading noise bias for wider day-to-day sampling variance (`0.31` versus `0.15`).

## Key parameters

Control daily resets, Lee-Mykland jump detection, realized kernels, and trailing windows across `realized` and `power_variation` with these six parameter groups:

| parameter | default | effect |
|---|---|---|
| `session`, `session_gap` | `None` | Session column paired with `session_gap="reset"` to reset intraday running sums at each trading day boundary. |
| `half_life` | required (or `lam`) | Decay half-life; pass `float("inf")` so every return inside a session or hard window carries equal weight. |
| `lm_window_rows`, `lm_alpha` (`realized`) | `None`, `0.01` | Local return window enabling per-row Lee-Mykland jump flags (`lm_jump_<t>`) at significance level `lm_alpha`. |
| `terms` (`power_variation`) | required | Dict mapping output names to power sums (`{"powers": [2]}`) or realized kernels (`{"kernel": "parzen", "bandwidth": 30}`). |
| `window_rows`, `window_size` | `None` | Hard trailing row or clock window for moving intraday estimates instead of session resets (`closed="right"` by default). |
| `max_state_bytes` | `262144` (256 KB) | Per-group byte limit capping hard-window buffers. |

## Check the result

**Check the false-alarm rate of `bns_<t>` on calm days.** Because `bns_<t>` is asymptotically standard normal without jumps, it should exceed `2.33` on roughly `1%` of calm sessions.

| what you see | what it means | what to do |
|---|---|---|
| `rv_<t>` and `bv_<t>` diverge on most days | either frequent jumps or microstructure noise, which affect the two estimators differently | compare `rv_<t>` against a `power_variation` realized kernel; if the kernel also sits below `rv_<t>`, microstructure noise is driving the gap |
| `rv_<t>` climbs monotonically as you sample faster | microstructure noise dominates at high sampling rates | sample at a coarser interval, or switch to a realized kernel |
| daily sums carry over variance from earlier days | `session` was omitted or `session_gap` was not set to `"reset"` | pass both `session` and `session_gap="reset"`, or use a fixed `window_size` / `window_rows` |

To forecast future conditional variance from daily returns rather than measuring intraday realized variance, switch to `garch` ([Forecast a return's variance](forecast-a-returns-variance.md)); for noise-robust realized covariance across multiple asynchronous assets, switch to `rcov` ([Estimate a block's covariance from ticks](estimate-a-blocks-covariance-from-ticks.md)).

## Next steps

Extend this workflow with related guides and references:

- [Forecast a return's variance](forecast-a-returns-variance.md) — model conditional volatility and multi-step variance forecasts with `garch`.
- [Estimate a block's covariance from ticks](estimate-a-blocks-covariance-from-ticks.md) — compute noise-robust realized covariance across assets with `rcov`.
- [`realized` reference](../models/volatility-and-distributions.md#realized--how-much-did-it-move-and-did-it-jump) — bipower variation, Barndorff-Nielsen-Shephard, and Lee-Mykland formulas.
- [`realized` output fields](../OUTPUTS.md#realized) — every field emitted by `realized` (see also [`power_variation`](../OUTPUTS.md#power_variation)).
