<!-- kind: how-to -->
# Forecast a series from its own past

Predict the next value of a time series (such as an hourly load or a daily spread) from its own past values without creating manual lag columns. Use `ar` to fit an exponentially weighted autoregression that maintains each target's lag buffer internally and selects the active lag order online as rows stream past.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipe (which builds its own Parquet input).
- Your target series in a column ordered by its [clock](../GLOSSARY.md#time), one row per step. To fit an independent autoregression per group, pass a `group` column ([Fit one model per group](fit-one-model-per-group.md)).
- Familiarity with [`rp.spec.ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ar) parameters and its equations in [MODELS.md](../models/forecasting-and-trees.md#ar--an-autoregression-on-the-targets-own-past).

## Fit the lags and choose how many

`ar` regresses each target on its own recent values using exponentially weighted least squares and predicts each row before learning it. When `select` is set, the model evaluates every lag order from `0` up to `lags` on the exact same rows after each learned row and predicts using the order chosen by the information criterion.

1. **List the target series in `targets`.** Each target maintains its own lag buffer and regression fit.
2. **Set `lags` to the maximum lag order you want to consider**, such as `10`, or pass an explicit list of lags such as `[1, 2, 24]` for an hourly series with a daily cycle.
3. **Pass `select="aicc"` or `select="bic"` to select the lag order online on every row.** Use `"aicc"` (Hurvich–Tsai finite-sample corrected AIC) or `"bic"` whenever a finite `half_life` is set, because decay bounds the effective sample size and uncorrected `"aic"` overfits at small effective sample sizes; `"hqic"` sits between `"aic"` and `"bic"`.
4. **Choose `half_life`.** Use `float("inf")` to weigh the entire history equally, or set a finite half-life in rows or clock units when dynamics drift over time.
5. **Pass exogenous `features` known at prediction time** (such as a calendar indicator). Their coefficients appear after the lag coefficients in `coef`.
6. **Run the query and read `pred_<t>`.** Predictions stay null until the target has accumulated `max(lags)` values and its fit is well-determined.

This recipe simulates `3,000` rows from an AR(2) process and compares three specs in one pass: all `10` lags, online order selection with `select="bic"` up to `10` lags, and the true order `2`:

<details>
<summary>Generate synthetic input data (<code>series.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate y[t] = 2 + 0.6*y[t-1] - 0.3*y[t-2] + N(0, 1) noise.
rng = np.random.default_rng(3)
y = [5.0, 5.0]
for e in rng.standard_normal(3_000):
    y.append(2.0 + 0.6 * y[-1] - 0.3 * y[-2] + e)
pl.DataFrame({"y": y}).write_parquet("series.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Compare fixed AR(10), online BIC selection up to lag 10, and the true AR(2).
inf = float("inf")
specs = [
    rp.spec.ar("all_10", targets=["y"], lags=10, half_life=inf),
    rp.spec.ar("bic", targets=["y"], lags=10, select="bic", half_life=inf),
    rp.spec.ar("true_2", targets=["y"], lags=2, half_life=inf),
]
out = pl.scan_parquet("series.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# Measure early (rows 20 to 199) and late (row 200 onward) mean squared error.
for spec in ("all_10", "bic", "true_2"):
    resid = out[spec].struct.field("resid_y")
    early, late = resid.filter(out["row"].is_between(20, 199)), resid.filter(out["row"] >= 200)
    print(f"{spec}: rows 20-199 {(early ** 2).mean():.3f}, rows 200 on {(late ** 2).mean():.3f}")
```

```text
all_10: rows 20-199 1.209, rows 200 on 1.015
bic: rows 20-199 1.058, rows 200 on 1.009
true_2: rows 20-199 1.047, rows 200 on 1.009
```

On rows 20 to 199, fitting all 10 lags incurs 21% extra error above the irreducible noise variance of 1 because its eight superfluous lags are still noisy. Online `select="bic"` tracks the true AR(2) closely from early in the stream, and all three converge toward `1` once enough rows accumulate.

## Read the chosen order

**Inspect the selected lags with `bank.coef()`.** Under `select`, every lag beyond the currently chosen order reports `0.0`:

```python
# Fit the BIC-selected spec and inspect its final lag coefficients.
bank = rp.ModelBank(specs[1:2])
bank.fit(pl.scan_parquet("series.parquet"))
print(", ".join(f"{term} {coef:.3f}" for term, coef in bank.coef().select("term", "coef").iter_rows()))
```

```text
intercept 2.008, lag1 0.612, lag2 -0.307, lag3 0.000, lag4 0.000, lag5 0.000, lag6 0.000, lag7 0.000, lag8 0.000, lag9 0.000, lag10 0.000
```

BIC selects `2` lags and recovers coefficients close to the planted `0.6` and `−0.3`, zeroing lags `3` through `10`.

## Key parameters

Control lag orders, online model selection, clock spacing, and regularization on `rp.spec.ar` with these six parameters:

| parameter | default | effect |
|---|---|---|
| `lags` | required | Integer maximum lag order (`1..lags`) or explicit list of positive lags (such as `[1, 2, 24]`). |
| `select` | `None` | Online lag-order selector (`"aic"`, `"aicc"`, `"bic"`, or `"hqic"`) evaluating orders `0..lags` on every row; prefer `"aicc"` (or `"bic"`) under a finite `half_life`; requires `ridge=0` (or omitted). |
| `half_life` | required (or `lam`) | Decay half-life in rows or clock units (`float("inf")` weighs all history equally). |
| `features` | `None` | Optional exogenous feature columns known at prediction time, appended after the lag coefficients in `coef`. |
| `spacing` | `None` | Fixed clock interval per lag step on a clocked stream so missing timestamps leave holes instead of shifting lags. |
| `ridge`, `window_size` | `0`, `None` | Optional L2 penalty (refused beside `select`) and optional hard clock window cutoff (`closed="right"` by default). |

## Check the result

**Compare the mean of squared `resid_<t>` against the target's unconditional variance.** A useful autoregression achieves lower squared error than the raw series variance and approaches the underlying noise variance once correctly specified.

| what you see | what it means | what to do |
|---|---|---|
| `pred_<t>` is null for a few rows after a session change or gap | the model cleared its lag buffer because rows across the gap are not adjacent, while preserving the learned fit | nothing; the next `max(lags)` learned values refill the buffer automatically |
| lag 24 on an hourly series points to the wrong hour after a missing row | lags count learned rows by default rather than elapsed clock units | pass `spacing="1h"` on a temporal clock so each lag spans exact hours and missing hours stay holes |
| the chosen order hits `lags` on most rows | the series carries autocorrelation beyond your maximum lag cap | increase `lags`, or pass an explicit lag list that includes a seasonal lag |
| `ValueError` saying `select` requires `ridge` `0` | AIC, BIC, and HQIC compare unpenalized least-squares fits | omit `ridge` (or set `ridge=0`) when using `select` |

For repeating seasonal cycles with moving-average terms or damped trends, switch to `sarima` or seasonal `holt` ([Forecast a seasonal series](forecast-a-seasonal-series.md)); for multiple interacting series, switch to `vector_ar` ([Forecast several series together](forecast-several-series-together.md)).

## Next steps

Extend this workflow with related guides and references:

- [Forecast a seasonal series](forecast-a-seasonal-series.md) — fit `sarima` or seasonal Holt-Winters when periodic structure dominates.
- [Forecast several series together](forecast-several-series-together.md) — fit joint lags and Granger tests across series with `vector_ar`.
- [`ar` reference](../models/forecasting-and-trees.md#ar--an-autoregression-on-the-targets-own-past) — lag buffer rules, information criteria, and clock-spacing equations.
- [`ar` output fields](../OUTPUTS.md#ar) — every prediction, residual, and lag coefficient field emitted by `ar`.
