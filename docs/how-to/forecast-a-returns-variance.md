<!-- kind: how-to -->
# Forecast a return's variance

Estimate how large the next return is likely to be for position sizing, risk limits, or residual standardization. Use `garch` to learn conditional volatility parameters one row at a time and emit one-step and multi-step variance predictions (`forecast_rows`) before learning each row. You can switch between symmetric, asymmetric, and long-memory volatility processes (`vol`) and include pre-known exogenous drivers (`features`).

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipes (each recipe writes its own Parquet input).
- A column of returns or zero-mean residuals exhibiting volatility clustering, one row per period in [clock](../GLOSSARY.md#time) order. For one volatility model per asset, pass a `group` column ([Fit one model per group](fit-one-model-per-group.md)).
- Familiarity with [`rp.spec.garch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.garch) parameters and the process equations in [MODELS.md](../models/volatility-and-distributions.md#garch--how-large-will-the-next-return-be).

## Forecast the next row's variance and a longer return's

`garch` estimates parameters online by recursive quasi-maximum likelihood and emits each row's conditional variance before learning that row. Without `half_life` every learned observation weighs equally in the likelihood; with one, a row's evidence decays with its age, and a half-life under about 100 learned rows never identifies the fit.

1. **List return columns in `targets`.** Each target fits an independent volatility process with its own parameters.
2. **Choose the volatility dynamics with `vol`.** Keep `"garch"` for symmetric volatility clustering, switch to `"gjr"` or `"egarch"` for asymmetric leverage effects, or use `"figarch"` for slow long-memory decay.
3. **Pass `dist="t"` (or `"skewt"` on `"garch"`) for heavy-tailed innovations** when standardized returns still show fat tails. Degrees of freedom are learned online.
4. **Add multi-step horizons with `forecast_rows`.** Passing `forecast_rows=[5, 20]` emits `var_h5_<t>` (the single-period variance four rows ahead) and `var_sum_h20_<t>` (the cumulative 20-row return variance). Horizons always count learned rows rather than clock durations.
5. **Run the query and read `var_<t>`.** Opening rows stay null while startup buffers gather evidence: first `below_warm_rows` (`64` rows by default), then `not_identified` until a likelihood-ratio test separates time-varying variance from constant variance.

This recipe simulates `20,000` returns from a GARCH(1,1) process (`omega=0.05`, `alpha=0.08`, `beta=0.9`, long-run variance `2.5`) and estimates both one-step variance and cumulative 20-row variance:

<details>
<summary>Generate synthetic input data (<code>returns.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 20,000 GARCH(1,1) returns (omega=0.05, alpha=0.08, persistence=0.98).
rng = np.random.default_rng(7)
n = 20_000
r, var = np.zeros(n), np.zeros(n)
s = 2.5                                             # unconditional variance: 0.05 / (1 - 0.98)
# Draw each return from the conditional variance determined by strictly prior rows.
for i in range(n):
    var[i] = s                                      # true pre-row conditional variance
    r[i] = np.sqrt(s) * rng.standard_normal()
    s = 0.05 + 0.08 * r[i] ** 2 + 0.9 * s
pl.DataFrame({"ret": r, "true_var": var}).write_parquet("returns.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Fit GARCH(1,1) and emit 5-row and 20-row variance horizons on every row.
spec = rp.spec.garch("vol", targets=["ret"], forecast_rows=[5, 20])
out = (
    pl.scan_parquet("returns.parquet").rheon.fit_predict([spec]).collect()
    .select("true_var", pl.col("vol").struct.unnest()).with_row_index("row")
)

# Check startup withholding counts and compare outputs against true variance on rows 10,000 to 10,002.
print(out.group_by("withheld_reason").len().sort("len"))
print(out.filter(pl.col("row").is_between(10_000, 10_002)).select("row", "true_var", "var_ret", "var_h5_ret", "var_sum_h20_ret"))
```

```text
shape: (3, 2)
┌─────────────────┬───────┐
│ withheld_reason ┆ len   │
│ ---             ┆ ---   │
│ cat             ┆ u32   │
╞═════════════════╪═══════╡
│ below_warm_rows ┆ 64    │
│ not_identified  ┆ 1984  │
│ null            ┆ 17952 │
└─────────────────┴───────┘
shape: (3, 5)
┌───────┬───────────┬───────────┬────────────┬─────────────────┐
│ row   ┆ true_var  ┆ var_ret   ┆ var_h5_ret ┆ var_sum_h20_ret │
│ ---   ┆ ---       ┆ ---       ┆ ---        ┆ ---             │
│ u32   ┆ f64       ┆ f64       ┆ f64        ┆ f64             │
╞═══════╪═══════════╪═══════════╪════════════╪═════════════════╡
│ 10000 ┆ 13.025023 ┆ 12.895267 ┆ 12.239079  ┆ 228.840865      │
│ 10001 ┆ 12.327857 ┆ 12.317317 ┆ 11.696412  ┆ 218.846729      │
│ 10002 ┆ 11.145107 ┆ 11.310541 ┆ 10.75087   ┆ 201.427788      │
└───────┴───────────┴───────────┴────────────┴─────────────────┘
```

After `2,048` startup rows, `garch` reports conditional variance on every remaining row. At row `10,000`, variance stands above `5×` its `2.5` long-run level, so `var_h5_ret` mean-reverts downward while `var_sum_h20_ret` sums the expected 20-row variance for a 20-period risk limit.

This snippet measures relative error against exact analytical ground truth from row `5,000` onward and inspects the learned parameters:

```python
# Compare one-step and 20-step cumulative variances against exact analytical ground truth.
truth20 = np.array([np.sum(2.5 + 0.98 ** np.arange(20) * (v - 2.5)) for v in var])
late = out.with_columns(pl.Series("true_sum20", truth20)).filter(pl.col("row") >= 5_000)
for field, truth in (("var_ret", "true_var"), ("var_sum_h20_ret", "true_sum20")):
    print(f"{field}: mean |forecast - truth| / truth {((late[field] - late[truth]).abs() / late[truth]).mean():.3f}")

# Inspect the final estimated GARCH parameters via bank.coef().
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("returns.parquet"))
for term, coef in bank.coef().select("term", "coef").iter_rows():
    print(f"{term}: {coef:.3f}")
```

```text
var_ret: mean |forecast - truth| / truth 0.025
var_sum_h20_ret: mean |forecast - truth| / truth 0.033
omega: 0.043
alpha: 0.073
beta: 0.908
```

Both horizons stay within about `3%` of ground truth, and the fitted parameters closely recover `0.05`, `0.08`, and `0.9`.

## Compare GARCH, GJR, EGARCH, and FIGARCH

Equity and credit returns rarely react symmetrically to shocks: negative returns typically amplify next-period volatility much more than positive returns of equal magnitude (the leverage effect). Pick `vol` according to your asymmetry, exogenous-input, and memory requirements:

| `vol` | dynamics and asymmetry | `features` (GARCH-X) | allowed `dist` | state per target |
|---|---|---|---|---|
| `"garch"` | symmetric GARCH(1,1): equal reaction to positive and negative shocks | non-negative inputs (`x >= 0`, `π >= 0`) | `"normal"`, `"t"`, `"skewt"` | `168` bytes |
| `"gjr"` | adds `γ 1[e_{t−1} < 0] e²_{t−1}`; positive `γ` lifts variance more after falls | non-negative inputs (`x >= 0`, `π >= 0`) | `"normal"`, `"t"` | `216` bytes |
| `"egarch"` | models `ln s_t` with `α(\|z\| − √(2/π)) + γ z`; negative `γ` captures leverage and positivity holds automatically | inputs of any sign (`π` unconstrained) | `"normal"` | `728` bytes |
| `"figarch"` | fractionally integrated long memory over `truncation` lags (default `1,000`) | none | `"normal"` | `216 + 8M` bytes |

1. **Start with `vol="gjr"` when negative returns spike volatility and you want `dist="t"`** or direct variance-scale interpretation (`coef` reports `omega`, `alpha`, `gamma`, `beta`).
2. **Choose `vol="egarch"` when you want log-variance dynamics or signed exogenous `features`** (such as signed sentiment or macro surprises that can either lift or lower variance).
3. **Choose `vol="figarch"` when squared-return autocorrelation decays slowly like a power law** rather than exponentially. Pass `truncation` to trade lag horizon against memory.

This recipe simulates asymmetric returns with a strong leverage effect (`γ = 0.14` on negative shocks) and compares symmetric `"garch"`, `"gjr"`, and `"egarch"` in a single bank:

<details>
<summary>Generate synthetic input data (<code>asym.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Simulate 15,000 returns with leverage asymmetry (negative shocks add 0.14*r^2 to next variance).
asym_rng = np.random.default_rng(19)
asym_n = 15_000
asym_r, asym_var = np.zeros(asym_n), np.zeros(asym_n)
asym_s = 1.0
# Step conditional variance forward with an extra 0.14 term on negative returns.
for i in range(asym_n):
    asym_var[i] = asym_s
    asym_r[i] = np.sqrt(asym_s) * asym_rng.standard_normal()
    shock = asym_r[i] ** 2
    asym_s = 0.05 + (0.04 + (0.14 if asym_r[i] < 0 else 0.0)) * shock + 0.85 * asym_s
pl.DataFrame({"ret": asym_r, "true_var": asym_var}).write_parquet("asym.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Fit symmetric GARCH, GJR-GARCH, and EGARCH together in one streaming pass.
asym_specs = [
    rp.spec.garch("sym", targets=["ret"], vol="garch"),
    rp.spec.garch("gjr", targets=["ret"], vol="gjr"),
    rp.spec.garch("egarch", targets=["ret"], vol="egarch"),
]
asym_bank = rp.ModelBank(asym_specs)
asym_out = pl.concat(asym_bank.fit_predict_batches(pl.scan_parquet("asym.parquet"))).with_row_index("row")
asym_late = asym_out.filter(pl.col("row") >= 5_000)

# Compare relative variance error and inspect each asymmetric model's gamma term.
for name in ("sym", "gjr", "egarch"):
    rel = ((asym_late[name].struct.field("var_ret") - asym_late["true_var"]).abs() / asym_late["true_var"]).mean()
    print(f"{name}: mean |forecast - truth| / truth {rel:.3f}")
print(asym_bank.coef().filter(pl.col("term") == "gamma").select("spec", "term", pl.col("coef").round(3)))
```

Both `"gjr"` (positive `gamma`) and `"egarch"` (negative `gamma`) separate downward shocks from upward shocks, reducing relative variance error compared to symmetric `"garch"`.

## Add an input known before the return

Adding exogenous `features` (GARCH-X) lets a known event lift variance on its own row instead of reacting only after the return arrives. Under `"garch"` and `"gjr"`, the variance equation becomes `s_t = ω + π·x_t + α e²_{t−1} + β s_{t−1}`, learning `π` online alongside the volatility parameters.

1. **Pass pre-known columns in `features`.** Because `garch` reads each row's current feature values, every input must be known before that row's return—such as an earnings calendar or a prior-day volatility column shifted with `pl.col("x").shift(1)`.
2. **Keep features non-negative under `"garch"` and `"gjr"`.** Both inputs and `π` stay at `0` or above so variance stays positive. Any row with a negative input is withheld as `feature_negative` and learns nothing. Switch to `"egarch"` if an input takes negative values.

This recipe plants a scheduled announcement on `5%` of days that adds `2.0` to that day's variance, comparing plain GARCH against GARCH-X:

```python
# Simulate returns whose conditional variance jumps by +2.0 on pre-known announcement days (5% rate).
rng = np.random.default_rng(8)
news = (rng.random(n) < 0.05).astype(float)
r, var = np.zeros(n), np.zeros(n)
s_prev, r_prev = 2.5, 0.0
# Generate each day's true variance (including announcement effect) and draw its return.
for i in range(n):
    var[i] = 0.05 + 2.0 * news[i] + 0.08 * r_prev ** 2 + 0.9 * s_prev
    r[i] = np.sqrt(var[i]) * rng.standard_normal()
    s_prev, r_prev = var[i], r[i]
pl.DataFrame({"ret": r, "news": news, "true_var": var}).write_parquet("news.parquet")

# Fit plain GARCH alongside GARCH-X with the announcement indicator as a feature.
specs = [rp.spec.garch("plain", targets=["ret"]), rp.spec.garch("with_news", targets=["ret"], features=["news"])]
out = pl.scan_parquet("news.parquet").rheon.fit_predict(specs).collect().with_row_index("row").filter(pl.col("row") >= 5_000)

# Compare relative variance error on announcement days vs. quiet days and inspect pi_news.
for name in ("plain", "with_news"):
    err = (out[name].struct.field("var_ret") - out["true_var"]).abs() / out["true_var"]
    print(f"{name}: announcement days {err.filter(out['news'] == 1).mean():.3f}, other days {err.filter(out['news'] == 0).mean():.3f}")
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("news.parquet"))
print(bank.coef().filter(term="pi_news").select("spec", "term", "coef"))
```

```text
plain: announcement days 0.256, other days 0.125
with_news: announcement days 0.016, other days 0.020
shape: (1, 3)
┌───────────┬─────────┬──────────┐
│ spec      ┆ term    ┆ coef     │
│ ---       ┆ ---     ┆ ---      │
│ str       ┆ str     ┆ f64      │
╞═══════════╪═════════╪══════════╡
│ with_news ┆ pi_news ┆ 2.072051 │
└───────────┴─────────┴──────────┘
```

Plain GARCH misses announcement days by `25.6%` and distorts its parameters on quiet days (`12.5%` error). Adding `news` recovers `pi_news ≈ 2.07` and drops relative error on both sets of days to `2%`.

## Key parameters

Select the volatility dynamics, tail distribution, multi-step horizons, and exogenous inputs with these core `garch` parameters:

| parameter | default | effect |
|---|---|---|
| `vol` | `"garch"` | Volatility process: `"garch"` (symmetric), `"gjr"` (leverage), `"egarch"` (log-variance), or `"figarch"` (long memory). |
| `dist` | `"normal"` | Innovation distribution: `"normal"`, `"t"` (`"garch"` / `"gjr"`), or `"skewt"` (`"garch"` only). |
| `forecast_rows` | `None` | Multi-step horizons (list or named dict of row counts) emitting single-period `var_h<h>_<t>` and cumulative `var_sum_h<h>_<t>`. |
| `features` | `None` | Pre-known exogenous variance drivers (GARCH-X); must be non-negative on `"garch"` and `"gjr"`, signed allowed on `"egarch"`. |
| `truncation` | `1,000` (for `"figarch"`) | Number of squared-return lags retained by `"figarch"` (`8` bytes per lag per group). |
| `warm_rows` | `None` (`64` without features) | Startup rows buffered before the first likelihood fit (`max(64, next_power_of_two(8 * n_free))` when unset). |

## Check the result

**Inspect standardized returns `zscore_<t>` (`ret / sqrt(var_<t>)`).** Under well-calibrated normal innovations, `zscore_<t> ** 2` averages `1.0`, and roughly `5%` of observations exceed `±1.96`:

```python
# Verify standardized residuals from the first GARCH(1,1) recipe have unit variance and ~5% 1.96-tail rate.
z = late["zscore_ret"]
print(f"mean of zscore squared {(z ** 2).mean():.3f}; share past 1.96 {(z.abs() > 1.96).mean():.4f}")
```

```text
mean of zscore squared 0.996; share past 1.96 0.0494
```

| what you see | what it means | what to do |
|---|---|---|
| `var_<t>` stays null for thousands of rows with `not_identified` | startup data has not yet separated time-varying volatility from constant variance | wait for more rows; if volatility is truly constant, use `ewm_moments` or `realized` instead |
| `withheld_reason` reports `not_converged` | the startup optimizer has not reached its optimum | wait; startup retries automatically once the buffered row count doubles |
| mean squared `zscore_<t>` sits well above `1` | variance estimates are systematically low, often during scheduled events | add the pre-known driver column in `features` |
| more than `5%` of `zscore_<t>` exceed `±1.96` while mean square stays near `1` | standardized innovations remain heavier-tailed than Gaussian | pass `dist="t"` (or `"skewt"` on `"garch"`) |
| every row `not_identified` under `half_life` | a half-life too short for its rows to localize the parameters | lengthen `half_life` to several hundred rows, or use `ew_cov` for a short memory |

For time-varying correlations across multiple return series, switch to `dcc` in [Forecast the correlation between returns](forecast-the-correlation-between-returns.md). For nonparametric intraday variance and jump decomposition use `realized` in [Measure realized variance and jumps](measure-realized-variance-and-jumps.md), or use `ewm_moments` in [Track exponentially weighted moments](track-exponentially-weighted-moments.md) for simple exponential variance smoothing.

## Next steps

Extend this workflow with related guides and references:

- [`garch` in MODELS.md](../models/volatility-and-distributions.md#garch--how-large-will-the-next-return-be) — volatility equations, startup identification checks, and parameter bounds.
- [`garch` in OUTPUTS.md](../OUTPUTS.md#garch) — exact output field names, multi-step horizon columns, and withholding codes.
- [Forecast the correlation between returns](forecast-the-correlation-between-returns.md) — extend per-asset volatility models to dynamic correlations with `dcc`.
- [Measure realized variance and jumps](measure-realized-variance-and-jumps.md) — separate continuous intraday volatility from jumps with `realized`.
