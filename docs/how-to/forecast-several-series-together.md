<!-- kind: how-to -->
# Forecast several series together

Predict multiple interacting time series jointly—such as an interest rate and a credit spread—test online whether one series leads another (Granger causality), and inspect how shocks propagate across series. Use `vector_ar` to fit a vector autoregression (`VAR(p)`) in one streaming pass with automatic lag selection and impulse-response queries.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipe (which writes its own Parquet input).
- All target series as columns in one frame ordered by [clock](../GLOSSARY.md#time), one row per step. Because `vector_ar` learns jointly, rows where any target is null are still predicted but skipped for learning and lag entries.
- Familiarity with [`ar`](../models/forecasting-and-trees.md#ar--an-autoregression-on-the-targets-own-past), which the recipe runs beside `vector_ar` as a single-series baseline ([Forecast a series from its own past](forecast-a-series-from-its-own-past.md)).
- Reference for [`rheon.spec.vector_ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.vector_ar), [`ModelBank.vector_ar`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.vector_ar), and the equations in [MODELS.md](../models/forecasting-and-trees.md#vector_ar--a-vector-autoregression-with-granger-tests).

## Fit the series together and choose the order

`vector_ar` regresses every target on the previous `lags` rows of all targets via exponentially weighted least squares, predicting each row before learning it. Because the model maintains the lag buffer internally, you do not build lag columns in Polars. Without decay, its coefficients match statsmodels' `VAR` on the same rows.

1. **List every interacting series in `targets`.**
2. **Set `lags` to the maximum order to consider and pass `select="aicc"` or `select="bic"`** to pick the active order at each solve (other choices are `"aic"`, `"hqic"`, and `"fpe"`). Prefer `"aicc"` (Bedrick–Tsai finite-sample corrected AIC) or `"bic"` whenever a finite `half_life` is set, since decay keeps the effective sample size bounded and uncorrected `"aic"` tends to overfit.
3. **Choose `half_life`.** Use `float("inf")` for equal weights across the full stream, or a finite half-life in rows or clock units when cross-series relationships drift.
4. **Benchmark `vector_ar` against `ar` in the same bank.** When one series genuinely drives another, `vector_ar` achieves lower squared error on the driven target.

This recipe simulates `3,000` rows where `rate` follows its own lag (`0.6`) and `spread` depends on its own lag (`0.3`) plus two lags of `rate` (`0.5` at lag `-1` and `0.2` at lag `-2`). It compares `ar` against `vector_ar`:

<details>
<summary>Generate synthetic input data (<code>pair.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate rate (AR(1)) driving spread with lags 1 and 2 (rate[-1], rate[-2]), unit-variance noise.
rng = np.random.default_rng(27)
n = 3_000
rate, spread = np.zeros(n), np.zeros(n)
for t in range(2, n):
    rate[t] = 0.6 * rate[t - 1] + rng.standard_normal()
    spread[t] = 0.3 * spread[t - 1] + 0.5 * rate[t - 1] + 0.2 * rate[t - 2] + rng.standard_normal()
pl.DataFrame({"rate": rate, "spread": spread}).write_parquet("pair.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Fit independent AR models alongside a joint VAR with BIC order selection and Granger tests.
inf = float("inf")
specs = [
    rp.spec.ar("own", targets=["rate", "spread"], lags=6, select="bic", half_life=inf),
    rp.spec.vector_ar("joint", targets=["rate", "spread"], lags=6, select="bic", half_life=inf,
                      causality=[{"caused": "spread", "causing": "rate"}, {"caused": "rate", "causing": "spread"}]),
]
out = pl.scan_parquet("pair.parquet").rheon.fit_predict(specs).collect()

# Compare out-of-sample MSE after row 100 and check the final selected lag order.
for spec in ("own", "joint"):
    errors = [(out[spec].struct.field(f"resid_{t}").slice(100) ** 2).mean() for t in ("rate", "spread")]
    print(f"{spec}: rate {errors[0]:.2f}, spread {errors[1]:.2f}")
print(f"order chosen on the last row: {out['joint'][-1]['order']}")
```

```text
own: rate 1.07, spread 1.42
joint: rate 1.07, spread 0.96
order chosen on the last row: 2
```

Both models reach `1.07` MSE on `rate` (near the noise variance of `1`). On `spread`, `vector_ar` cuts MSE from `1.42` to `0.96` by using `rate`'s past values, and BIC recovers the exact planted lag order `2`.

## Test which series leads

Each dictionary in `causality` runs an online Granger causality test asking whether lagged values of `causing` improve predictions of `caused` beyond `caused`'s own history. The test statistic and p-value are emitted on every row from the latest solve (`causality_kind` defaults to `"f"`, with `"wald"`, `"ssr_f"`, `"ssr_chi2"`, and `"lr"` available as alternatives).

1. **Declare each hypothesis in `causality`** as `{"caused": ..., "causing": ...}`. The recipe tests both directions between `rate` and `spread`.
2. **Inspect `causality<i>_p`**, where `i` is the test's zero-based index in `causality`. Persistently small p-values confirm a predictive lead.

This snippet checks both directional p-values at rows `100`, `500`, and `2,999`:

```python
# Inspect both Granger causality p-values at three points along the stream.
for row in (100, 500, n - 1):
    r = out["joint"][row]
    print(f"row {row}: rate leads spread p = {r['causality0_p']:.1e}, spread leads rate p = {r['causality1_p']:.2f}")
```

```text
row 100: rate leads spread p = 6.3e-08, spread leads rate p = 0.31
row 500: rate leads spread p = 5.9e-45, spread leads rate p = 0.14
row 2999: rate leads spread p = 1.1e-284, spread leads rate p = 0.29
```

`rate` leading `spread` is unmistakable by row `100` (`p = 6.3e-08`) and sharpens with every new row, while the reverse test stays insignificant (`p = 0.14` to `0.31`).

## Read how a shock spreads

`bank.vector_ar()` computes multi-step structural summaries directly from the bank's latest moments without extra streaming state: impulse-response functions (`irf`), forecast-error variance decompositions (`fevd`), and companion-matrix stability (`stability`).

1. **Fit a `ModelBank` with your `vector_ar` spec.**
2. **Call `bank.vector_ar(table="irf", steps=...)`** to measure how each `response` series reacts `period` steps after a unit shock to an `impulse` series.
3. **Call `bank.vector_ar(table="fevd", steps=...)`** to see what share of each series' `horizon`-step error variance comes from shocks to each variable.
4. **Call `bank.vector_ar(table="stability")`.** When every companion-matrix root has modulus strictly below `1`, the system is `stable` and shocks decay away.

```python
# Fit the joint VAR spec into a bank so we can query post-fit structural tables.
bank = rp.ModelBank([specs[1]])
bank.fit(pl.scan_parquet("pair.parquet"))

# Query spread's reaction over 4 steps following a unit shock to rate.
irf = bank.vector_ar(table="irf", steps=4).filter(response="spread", impulse="rate")
print("spread after a rate shock:", ", ".join(f"{v:.2f}" for v in irf["value"]))

# Query the 10-step error variance decomposition of spread.
fevd = bank.vector_ar(table="fevd", steps=10).filter(horizon=10, response="spread")
print("spread's variance 10 rows ahead:", ", ".join(f"{s} {v:.0%}" for s, v in fevd.select("shock", "share").rows()))

# Check companion-matrix stability (all root moduli below 1).
roots = bank.vector_ar(table="stability")
print(f"largest modulus {roots['modulus'][0]:.2f}, stable: {roots['stable'][0]}")
```

```text
spread after a rate shock: 0.00, 0.48, 0.62, 0.48, 0.31
spread's variance 10 rows ahead: rate 50%, spread 50%
largest modulus 0.50, stable: True
```

A shock to `rate` hits `spread` one step afterward (`0.48`), peaks at step `2` (`0.62`), and then decays cleanly. At a 10-row horizon, `rate` shocks account for `50%` of `spread`'s error variance, and the largest root modulus (`0.50`) confirms stability.

## Key parameters

Configure lag order, automatic order selection, online Granger causality tests, and post-fit structural queries with these parameters:

| parameter | default | effect |
|---|---|---|
| `targets` (`vector_ar`) | required | Interacting target columns modeled jointly in the `VAR(p)` system (rows with any null target skip learning). |
| `lags` (`vector_ar`) | required | Maximum lag order `p` held in the internal lag buffer; resets across session changes or gaps past `gap_cap`. |
| `select` (`vector_ar`) | `None` (fixed `lags`) | Online order selection criterion (`"aicc"`, `"bic"`, `"aic"`, `"hqic"`, or `"fpe"`); prefer `"aicc"` (or `"bic"`) under a finite `half_life`; requires `ridge=None` (`0.0`). |
| `causality` (`vector_ar`) | `None` | List of `{"caused": ..., "causing": ...}` dicts emitting `causality<i>_stat` and `causality<i>_p` (`causality_kind` defaults to `"f"`). |
| `half_life` (`vector_ar`) | required (or `lam`) | Exponential decay in rows or clock units (`float("inf")` weights every row equally to match batch `VAR`). |
| `table` (`bank.vector_ar`) | `"irf"` | Post-fit query table (`"irf"`, `"orth_irf"`, `"fevd"`, `"stability"`, `"mean"`, `"order"`, or `"causality"`) with horizon `steps` (default `10`). |

## Check the result

**Compare per-target MSE between `vector_ar` and `ar`.** Independent targets perform similarly under both models, while driven targets improve under `vector_ar`. **Check Granger p-values across multiple rows** rather than a single point—real predictive leads remain consistently small as new data arrives.

| what you see | what it means | what to do |
|---|---|---|
| `pred_<t>` stays null on the opening rows | lags are filling, then the fit waits until it is identified and estimation error stays within noise | nothing; predictions start automatically once warm-up passes |
| `pred_<t>` turns null briefly after a gap | a session boundary or a gap past `gap_cap` cleared the lag buffer because rows are not adjacent | nothing; the next `lags` learned rows refill the buffer |
| `vector_ar` has higher MSE than `ar` on every target | no series predicts another, so extra cross-series parameters add estimation variance | switch to `ar` |
| targets go missing on different rows | `vector_ar` skips learning on any row where any target is null | switch to `ar`, which tracks each target's history independently |
| `ValueError` saying `select` or `causality` needs `ridge` `0` | order selection and Granger tests apply to unpenalized least squares | omit `ridge` when using `select` or `causality` |
| `table="stability"` reports `stable` as `False` | at least one companion root sits on or outside the unit circle, so shocks persist | difference non-stationary series with Polars' `diff()` before the bank |

Switch to `ar` in [Forecast a series from its own past](forecast-a-series-from-its-own-past.md) when series do not drive each other or go missing on different rows. Use `sarima` in [Forecast a seasonal series](forecast-a-seasonal-series.md) for seasonal cycles, or `ew_cov(lags=...)` in [Find which series leads](find-which-series-leads.md) for pairwise cross-correlations.

## Next steps

Extend this workflow with these related guides and references:

- [Forecast a series from its own past](forecast-a-series-from-its-own-past.md) — fit independent `ar` models when targets have staggered nulls or no cross-series coupling.
- [Find which series leads](find-which-series-leads.md) — screen pairwise lead-lag correlations across columns with `ew_cov`.
- [`vector_ar` reference](../models/forecasting-and-trees.md#vector_ar--a-vector-autoregression-with-granger-tests) — VAR equations, companion stability, and Granger test sizing under decay.
- [Output fields for `vector_ar`](../OUTPUTS.md#vector_ar) and [`ModelBank.vector_ar`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.vector_ar) — per-row output schemas and post-fit structural tables.
