<!-- kind: reference -->
# Volatility, distributions, and sketches

Seven models estimate conditional return volatility, dynamic correlations, intraday jump variation, parametric densities, and streaming quantiles or tail means strictly before learning each row. Shared notation, stream parameters, warm-up gates, and memory caps live in [Models](../MODELS.md).

| model | learns by | state / per-row cost | decay (`half_life`) | hard window (`window_size`) | start here when |
|---|---|---|---|---|---|
| [`garch`](#garch--how-large-will-the-next-return-be) | step | $`O(1)`$ per target (FIGARCH $`O(M)`$) | decays the likelihood's evidence (half-life of 250 rows or more) | refused | conditional variance forecasting (GARCH, GJR, EGARCH, FIGARCH) |
| [`dcc`](#dcc--how-do-the-correlations-move-from-row-to-row) | step | $O(k^2)$ state, $O(p k^3)$ per row | decays targets `Q_bar`, `N_bar` & step | refused | time-varying correlation matrices over return series |
| [`realized`](#realized--how-much-did-it-move-and-did-it-jump) | accumulate | $O(1)$ per target (+ window ring) | decays RV, BV, TV, and TQ sums | exact row or clock window | realized variance, bipower variation, and jump tests |
| [`power_variation`](#power_variation--power-variation-and-kernel-weighted-autocovariance) | accumulate | $O(H)$ per term (+ window ring) | decays multipower & kernel sums | exact row or clock window | custom multipower sums, realized kernels, or HAC terms |
| [`dist_fit`](#dist_fit--what-values-will-the-target-take) | accumulate | 32–368 B/target (+ start buffer) | decays likelihood & moments | refused | parametric VaR, expected shortfall, PIT, and log scores |
| [`tdigest`](#tdigest--where-do-this-columns-quantiles-stand) | accumulate | ~14.5 KB/target (`delta=100`), $O(\delta \log \delta)$ | scales centroid weights (forward decay) | refused | rank-uniform quantiles on signed or zero-centered columns |
| [`ddsketch`](#ddsketch--how-large-are-this-columns-quantiles-and-tails) | accumulate | $O(\text{log-range}/\alpha)$ buckets (+ ring) | rounded bucket decay | exact row or clock window | relative-accuracy quantiles, tail means, or windowed sketches |

### `garch` — how large will the next return be?

*API:* [`rheon.spec.garch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.garch) — *Rust:* [`garch.rs`](../../crates/rheon-core/src/garch.rs) — *Outputs:* [fields](../OUTPUTS.md#garch)

Online conditional variance estimation across the GARCH family, fitting process parameters one row at a time.

| property | specification |
|---|---|
| **Use when** | Return or residual magnitudes cluster in time and you need out-of-sample conditional variance and multi-step variance forecasts; use [`ew_cov`](covariance-and-moments.md#ew_cov--exponentially-weighted-moments) for fixed-decay variance. |
| **Inputs & outputs** | `targets`, optional exogenous `features` (GARCH-X) → `var_<t>`, `zscore_<t>`, `coef`, optional `var_<h>_<t>` and `var_sum_<h>_<t>`. |
| **Cost & state** | $O(1)$ score step per target ($O(M)$ for FIGARCH); 168–728 B per target, 16 B more under a decay (+ startup buffer up to `max_state_bytes`). |
| **Decay & window** | `half_life` or `lam` decays each row's evidence in the likelihood (a half-life under about 100 rows never identifies the fit); refuses `window_size`; warm-up accepts `warm_span`. |
| **Warm-up & gates** | Default `min_weight=0`; adaptive MLE start withholds `below_warm_rows`, `not_converged`, or `not_identified` until LRT and localization pass. |

Use `garch` on returns or zero-mean residuals whose magnitude clusters in time, whenever you need a strictly out-of-sample variance estimate before each row arrives (for risk limits, position sizing, or standardized residuals downstream). Each target is modeled independently with its own parameters. Warm-up rows report null until an adaptive start (doubling from `64` rows by default) identifies the volatility process. Afterward, every row reports its conditional variance, its standardized residual, and—at each horizon in `forecast_rows`—both the single-step variance ahead and the cumulative return variance over that span.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.garch), and output fields in [OUTPUTS.md](../OUTPUTS.md#garch). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `window_size`, which `garch` refuses because a row leaving a window would leave a likelihood every later variance reads. Without `half_life` or `lam`, every learned row weighs equally in the likelihood; with one, a row's evidence decays with its age (see [Decay](#decay)). Optional `features` enter the variance equation as exogenous GARCH-X inputs. Row weights scale likelihood contributions. Rows with weight `0` or a null target emit pre-row fields without advancing lags or learning.

#### The processes

Let `s_t` denote the conditional variance of return `e_t` given prior rows, with standardized residual `z_t = e_t / √s_t`:

```math
\begin{aligned}
\texttt{garch:}\quad s_t &= \omega + \alpha e_{t-1}^2 + \beta s_{t-1} \\
\texttt{gjr:}\quad s_t &= \omega + \alpha e_{t-1}^2 + \gamma \mathbf{1}[e_{t-1} < 0]\, e_{t-1}^2 + \beta s_{t-1} \\
\texttt{egarch:}\quad \ln s_t &= \omega + \alpha\!\left(\lvert z_{t-1} \rvert - \sqrt{\frac{2}{\pi}}\right) + \gamma z_{t-1} + \beta \ln s_{t-1} \\
\texttt{figarch:}\quad s_t &= \frac{\omega}{1 - \beta} + \sum_{j=1}^M \lambda_j e_{t-j}^2 \\
\lambda_1 &= \phi - \beta + d, \qquad \lambda_j = \beta \lambda_{j-1} + \delta_j - \phi \delta_{j-1}, \qquad \delta_j = d \prod_{i=2}^j \frac{i - 1 - d}{i}
\end{aligned}
```

`vol` selects the volatility recursion, defaulting to GARCH(1,1). GJR adds asymmetric leverage so negative returns lift variance more than positive returns of equal size. EGARCH models log-variance directly, keeping variance positive without sign constraints. FIGARCH replaces exponential decay with power-law memory over squared returns truncated at `truncation` lags (default `1,000`). `dist` selects the innovation law: normal, Student's t (learning degrees of freedom `ν`, supported on `garch` and `gjr`), or Hansen's skewed t (learning both `ν` and skew `λ`, supported on `garch`). Pre-sample lags initialize to the `0.94^i`-weighted backcast of the first `75` squared returns.

**Exogenous inputs (GARCH-X).** Optional `features` enter the variance equation as inputs `x_t`, each with its own learned coefficient `π` (up to `8` inputs, unsupported with FIGARCH or variance targeting):

```math
\begin{aligned}
\text{garch-X:}\quad s_t &= \omega + \pi^\top x_t + \alpha e_{t-1}^2 + \beta s_{t-1} && (\pi \ge 0,\; x_t \ge 0) \\
\text{gjr-X:}\quad s_t &= \omega + \pi^\top x_t + \alpha e_{t-1}^2 + \gamma \mathbf{1}[e_{t-1} < 0]\, e_{t-1}^2 + \beta s_{t-1} \\
\text{egarch-X:}\quad \ln s_t &= \omega + \pi^\top x_t + \alpha\!\left(\lvert z_{t-1} \rvert - \sqrt{\frac{2}{\pi}}\right) + \gamma z_{t-1} + \beta \ln s_{t-1}
\end{aligned}
```

Like every model in `rheon`, `garch` reads `x_t` on the same row as the target because features are assumed known beforehand (matching `rugarch`'s `external.regressors`). Lag any prior-period measure such as realized variance before passing it. Under GARCH and GJR, both `π ≥ 0` and `x_t ≥ 0` keep variance positive. Any row with a negative input withholds output (`withheld_reason = "feature_negative"`) and skips learning, matching a null feature. Under EGARCH, both `x_t` and `π` may take any sign. Parameter sensitivities follow the filter recursion driven by each input: `∂s_t/∂π = x_t + β ∂s_{t−1}/∂π`, with EGARCH substituting `β − (α |z| + γ z)/2` for `β`.

#### The update

Each learned row of weight `w_t` steps parameters along the score of its log-likelihood `l_t = log f(z_t) − ½ ln s_t`. The score is `g_t = ½ w ∂ln s_t/∂θ`, where `w = z² − 1` under normal innovations and a bounded influence function under a t, with `∂ln s_t/∂θ` propagated recursively:

```math
\begin{aligned}
a_t &= \frac{w_t}{W_t} && (W_t = \text{total learned weight, including the start}) \\
H &\leftarrow H + a_t (I_t - H) && \left(I_t = \tfrac{1}{2} \frac{\partial \ln s}{\partial \theta} \frac{\partial \ln s}{\partial \theta}^\top \text{ or score outer product under } t\right) \\
\theta &\leftarrow \mathop{\mathrm{Proj}}\nolimits_H\!\bigl(\theta + a_t H^{-1} g_t\bigr)
\end{aligned}
```

`Proj_H` projects onto the admissible parameter set (persistence capped at `1 − 10⁻⁴`) in the metric of `H`. Unlike Euclidean projection—which can move downhill along flat ridges near `α + β ≈ 1`—projection in `H`'s metric preserves ascent. Student's t steps `ln(ν − 2)` so `ν` never crosses `2`.

**EGARCH stability guard.** EGARCH constrains parameters to `0 ≤ α ≤ 1`, `|γ| ≤ 1`, and `0 ≤ β < 1`. Variance stays between `10⁻⁶` and `10⁶` times the `0.94`-weighted (or running) mean square, growing only logarithmically beyond the upper guard so zero-return runs never pin the floor. To keep filter perturbations contracting, the running mean of `ln |β − (α |z| + γ z)/2|` (empirical Lyapunov exponent) stays strictly below `0`, backtracking any violating step. This condition permits news curves with `|γ| > α` where positive shocks lower variance, matching Nelson's model and `arch` wherever `arch`'s fit sits inside the box and contracts. This guard does not prove estimator consistency. Wintenberger's stricter stable-likelihood guard does, but excludes persistent contracting processes with `β` near `1`.

**Warm-up start and convergence.** The initial `warm_rows` rows (or `warm_span` clock span) are fitted by projected Newton from a small grid and replayed to initialize `H`. Without explicit warm-up settings, the first try uses `max(64, next_power_of_two(8 n_free))` rows (`64` without inputs) and doubles on retry, emitting null with `below_warm_rows`. Newton runs to machine precision and accepts a fit once its projected Newton gain inside the bounds is at most `10⁻⁶` nats. That gain is `½ gᵀ M⁻¹ g` in the interior, or the `M`-metric projected step on an active boundary such as `α = 0` in GJR or `α + β` at `1 − 10⁻⁴`. Fits short of that optimum never hand off to online stepping and withhold with `not_converged`.

**Identification gate.** When returns have constant variance, `β` becomes unidentifiable whenever `α = 0` and any fit along that flat ridge is pure noise. A start therefore opens only after passing three checks:

1. **Likelihood-ratio test against constant variance:** `2 (l_fit − l_const)` at Kish's effective count must exceed χ² for the constant-variance restrictions. Under Gaussian QML (`dist="normal"`), the statistic divides by `max(c_z, c_satt)`, where `c_z = max(1, (κ̂_z − 1) / 2)` uses the fitted standardized residuals `y / √s` and `c_satt` is Kent's (1982) Satterthwaite QML factor on the tested dynamics block (Bollerslev and Wooldridge 1992). That keeps null starts within three times the stated level down to `t(3)` without penalizing genuine Gaussian GARCH or GARCH-X. Because `c_z` scales with the fourth moment of standardized residuals, heavy-tailed series or even a single extreme shock (inflating the divisor roughly as `z⁴ / n`) can lengthen the wait before `dist="normal"` starts. Use `dist="t"` or `"skewt"` on heavy-tailed or outlier-prone returns so the likelihood handles extreme shocks directly (keeping the factor at `1`). Restrictions count `2` for `garch` (`α = β = 0`), `3` for `gjr`, `egarch`, and `figarch` (`d = 0`, `φ = β` collapsing to `ω/(1 − β)`), plus `1` per input (`π = 0`). The `0.001` alpha budget is spent as `0.001 / (j (j + 1))` on try `j`, summing to `0.001` across all tries. First-try cuts are `15.2` (2 restrictions), `17.7` (3), and `20.0` (4), rising for 2 restrictions to `17.4` on try `2` and `23.2` on try `10`. Constant-variance Student's t fits obey the same convergence tolerance.
2. **Parameter localization:** Asymptotic standard errors at Kish's count must bound each dimensionless parameter (`α`, `β`, `γ`, `γ/2`, `d`, `2/ν`, `λ/2`) within `1 / (2 Φ⁻¹(0.9995)) ≈ 0.152` of its domain width. Under Gaussian QML (`dist="normal"`), those expected Fisher errors multiply by `√c_z`, where `c_z = max(1, (κ̂_z − 1) / 2)` uses the fitted standardized residuals `y / √s`. That keeps a two-sided `99.9%` interval inside the domain. Without inputs, explicit `warm_rows`/`warm_span` starts bound relative errors on `SE(ω)/ω` at `1 / Φ⁻¹(0.90) ≈ 0.78`, shock feedback at `1 / Φ⁻¹(0.99) ≈ 0.43`, and `1 − P` at `2`. Default starts halve those bounds, take a third for t shape, and hold `1 − P` (plus `egarch`'s `α` and `1 − β`) to `1 / Φ⁻¹(0.975) ≈ 0.51`. Looser default bounds left online estimates `2×`–`7×` farther from `arch` at `10,000` and `100,000` rows. Active bounds—persistence at `1 − 10⁻⁴` (seen on BTCUSDT 1-minute closes), `ω` at its floor, or an uninformative input at `π = 0`—are not tested against zero. Very persistent interior processes (`0.999`) may exceed the default `16,372`-row buffer cap under default bounds and start sooner with an explicit `warm_rows`.
3. **Input conditioning (GARCH-X):** With exogenous inputs, collinear or constant features are rejected whenever any Cholesky pivot of the diagonally scaled variance-equation information matrix falls to or below `10⁻¹⁰` of the largest diagonal entry.

Rows failing identification (or all-zero starts) withhold with `not_identified`. Failed tries retain their buffer and retry once the buffer doubles, up to each target's share of `max_state_bytes` (`16,372` rows for one target at `256 KB`, `8,181` each for two). Once full, the buffer slides the latest rows indefinitely without resetting.

**Variance targeting.** Setting `variance_targeting=True` (`vol="garch"`, normal innovations) fixes `ω = v̄ (1 − α − β)` from the running mean square and learns only `α` and `β` using a Huber-clipped score. It requires finite fourth moments and is not more accurate. At persistence `0.98` over `8,000` rows, pre-row predictions lost a mean `3.4` nats to truth versus `2.8` nats with unconstrained `ω`, because `ω` rides on one stream-wide mean.

**State size.** Steady state takes `8 (2k + q + m + n(n + 1)/2 + 9)` bytes per target (`k` variance parameters, `q` inputs `π`, `m` shape parameters, `n` stepped coordinates), plus `512` bytes (`64` residual bins) on EGARCH. That totals `168` bytes for `garch`, `216` for `gjr`, `728` for `egarch`, `208` for `garch` with t, `288` for `garch` with two inputs, and `216 + 8 M` for `figarch` (`8,216` at `1,000` lags). Before handoff, the start buffer uses `16` bytes per row (`+8` per input) up to the target's share of `max_state_bytes`. A decay adds `16` bytes a target, its `V` and the mean of `z⁴` (`184` for `garch`). For `figarch`, the buffer and lag ring never coexist, taking `216 + max(16 rows, 8 M)` bytes (up to `500` warm-up rows at `1,000` lags add zero overhead).

#### Decay

Under `half_life` (or `lam`), each learned row's evidence decays with its age, `w · 0.5^(age / half_life)`, so the parameters follow a process that changes rather than the average of the whole stream. The one-pass recursion above keeps its form with the weight it divides by decayed, and the same gain `a_t` drives every running mean (the mean square, variance targeting's centering and slope, the inputs' `x̄`, EGARCH's news bins, and the mean of `z⁴`):

```math
\begin{aligned}
d_t &= 0.5^{\,\mathrm{age}_t / \mathrm{half\_life}}, \qquad W_t = d_t W_{t-1} + w_t, \qquad V_t = d_t^2 V_{t-1} + w_t^2 \
n_t &= W_t^2 / V_t && (\text{Kish's count, about } 2.885 \cdot \mathrm{half\_life} \text{ rows at unit weights}) \
a_t &= w_t / W_t
\end{aligned}
```

The recursion is first-order to the exact weighted QML fit of the same decayed rows: on simulated GARCH(1,1) series it lands a quarter to three quarters of a standard error from that fit, as near the true parameters. The start buffers its rows at their decayed weights and fits them as an undecayed start does, under the explicit start's full-width localization bounds whether or not `warm_rows` is given (the default's halved bounds failed 94% of rows at a half-life of 250).

**The running identification gate.** A decayed fit holds only about `2.885 · half_life` rows of evidence. Before each report its parameters are held to the start's localization bounds at the held information `H`, Kish's `n_t` and `c_z` (from the running mean of `z⁴`), with standard errors `√(c_z (H⁻¹)_ii / n_t)`. A row that fails withholds `not_identified` while the parameters keep stepping. On simulated GARCH(1,1) series, a fit is identified on none of the rows at half-lives of `25` to `50` rows, about `10%` at `100`, `80%` at `250` and all from `500`. Near the edge rows flicker between reported and withheld: `10–16%` at `250`, under `2%` at `500`, under `0.1%` from `1,000`. For a shorter memory use [`ew_cov`](covariance-and-moments.md#ew_cov--exponentially-weighted-moments), whose decayed mean square is an IGARCH with no constant and needs no parameters identified.

**Back to the start.** A started target whose decayed weight, the row's own included, falls below `n_free` times the row's weight (as after a gap of many half-lives) holds too little evidence to determine its parameters, and starts over. A gap of a few half-lives keeps stepping from the old parameters; `gap_cap` bounds how far one gap ages them.

#### Forecasts at horizons

`forecast_rows` requests multi-step variance projections at integer horizons `h` (counting from the current row, so `h = 1` equals `var_<t>`). Each horizon emits the single-step variance `h − 1` rows ahead (`var_h<h>_<t>`) and the cumulative `h`-row return variance (`var_sum_h<h>_<t>`), matching the variance span of an `h`-period option. Passing a dict names horizons directly (e.g., `forecast_rows={"week": 5, "month": 21}` writes `var_month_<t>`). All projections run strictly from pre-row state before learning the current row.

Multi-step recursions replace future squared returns with their projected variances (and half of that for GJR's asymmetric term), matching `arch`'s analytic formula:

```math
\begin{aligned}
\texttt{garch, gjr:}\quad f_1 &= s_t, \qquad f_h = \omega + \left(\alpha + \frac{\gamma}{2} + \beta\right) f_{h-1} \\
\texttt{egarch:}\quad f_h &= \exp(L_h) \prod_{j=1}^{h-1} M\!\bigl(\beta^{j-1}\bigr), \qquad L_1 = \ln s_t, \quad L_h = \omega + \beta L_{h-1} \\
M(c) &= \mathbb{E}\!\left[\exp\!\left(c\left(\alpha\!\left(\lvert z \rvert - \sqrt{\frac{2}{\pi}}\right) + \gamma z\right)\right)\right] \\
\texttt{figarch:}\quad f_h &= \frac{\omega}{1 - \beta} + \sum_{j=1}^M \lambda_j e_{t+h-1-j}^2 && \text{(forecast for each row at or after } t\text{)} \\
\text{sum:}\quad F_h &= f_1 + \dots + f_h
\end{aligned}
```

Under GARCH-X, horizon `1` uses `x_t`, and later steps hold inputs at their weighted mean `x̄`. Replacing `ω` with `ω̄ = ω + π'x̄` makes projections revert to the input-adjusted long-run variance.

GARCH and GJR revert geometrically to `ω/(1 − P)` (`P = α + γ/2 + β`). EGARCH uses Nelson's exact closed form under normal innovations, multiplying the exponentiated log-variance by the news MGF `M(c) = e^{−cα√(2/π)} [e^{(cα+cγ)²/2} Φ(cα + cγ) + e^{(cα−cγ)²/2} Φ(cα − cγ)]`. (`arch` estimates this by simulation and agrees within sampling error.) Multi-step projections are not clamped to the single-step filter bounds.

A single compensated pass up to the largest requested horizon populates all horizons with zero extra state. Per-step work is `4` multiply-adds for `garch` and `gjr`, `truncation + 2` for `figarch`, and `164` for `egarch` (five `exp`/`erfc` evaluations counted at `32` each). Any spec exceeding `max_forecast_work` (`2^20` per target per row by default) is refused upfront, capping horizons at `262,144` rows for `garch`, `6,393` for `egarch`, and `1,046` for `figarch` at `1,000` lags.

#### Rows and the clock

**Per-observation recursion.** Lags always refer to the previous learned row regardless of elapsed clock time, so gaps, `gap_cap`, and session boundaries never interrupt the filter; under a decay the clock ages the evidence (each step at most `gap_cap`), not the lags. Volatility parameters have no continuous-time duration form: `β` scales the prior observation's variance rather than an elapsed hour. Only warm-up accepts a clock span via `warm_span` (clock units or a duration such as `"1d"` on temporal clocks), warning past half of `max_state_bytes` and refusing at the cap. Multi-step horizons count learned rows rather than clock time. Zero-weight rows do not advance lags and read the same projections as the next learned row.

#### Example

**Recover true GARCH(1,1) parameters online.** Simulate `20,000` returns with `(ω, α, β) = (0.05, 0.08, 0.9)` and inspect the learned coefficients:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 20,000 returns from GARCH(1,1) with omega=0.05, alpha=0.08, beta=0.90.
rng = np.random.default_rng(7)
e, s, r = 0.0, 2.5, []
for z in rng.standard_normal(20_000):
    s = 0.05 + 0.08 * e * e + 0.9 * s
    e = np.sqrt(s) * z
    r.append(e)
pl.DataFrame({"r": r}).write_parquet("returns.parquet")

# Fit online: adaptive likelihood start once identified, then one score step per row.
model = rp.spec.garch("g", targets=["r"])
bank = rp.ModelBank([model])
bank.fit(pl.scan_parquet("returns.parquet"))

# Inspect fitted parameters against ground truth.
coef = {row["term"]: row["coef"] for row in bank.coef().iter_rows(named=True)}
print(f"alpha: true 0.08, found {coef['alpha']:.2f}")
print(f"beta: true 0.90, found {coef['beta']:.2f}")
```

```text
alpha: true 0.08, found 0.07
beta: true 0.90, found 0.91
```

#### See also

Related volatility and clustering models:

- [`ew_cov`](covariance-and-moments.md#ew_cov--exponentially-weighted-moments): fixed-decay running variance without parameter estimation.
- [`hawkes`](regimes.md#hawkes--how-much-does-each-event-excite-the-next): self-exciting clustering of event arrival times rather than return magnitudes.

#### Notes

**First-order parity with `arch`.** As a recursive prediction-error estimator with gain `1/W` from an MLE start, `garch` agrees with `arch`'s full-sample fit to first order. Across `50` simulated `10,000`-row streams per supported form, all parameters fell within `2` of `arch`'s standard errors. Cumulative log-likelihood loss versus `arch`'s path had median `0.9` times its theoretical expectation `(k/2)(ln(n/n₀) + 1)` (worst `2.6×`). By `100,000` rows, median parameter gap shrank to `0.04`–`0.14` standard errors.

**Omitted variants.** GARCH(2,2) (where `arch` splits its two `β` terms ambiguously) and skewed-t GJR (whose persistence reads `E[z² 1(z < 0)]` rather than half of `E[z²]`) are omitted. Student's t on EGARCH or FIGARCH (plus infinite multi-step variance `E e^{c|z|}` under t-EGARCH), APARCH, GED innovations, and conditional mean models remain omitted until validated online against `arch`.

### `dcc` — how do the correlations move from row to row?

*API:* [`rheon.spec.dcc`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dcc) — *Rust:* [`dcc.rs`](../../crates/rheon-core/src/dcc.rs) — *Outputs:* [fields](../OUTPUTS.md#dcc)

Dynamic conditional correlation (Engle 2002) and asymmetric DCC (Cappiello, Engle, and Sheppard 2006), tracking the full correlation matrix of `k` return series with two or three scalar parameters (fixed or learned row by row).

| property | specification |
|---|---|
| **Use when** | Correlations among return series move dynamically or spike in joint sell-offs (`asymmetric=True`); use [`deco`](covariance-and-moments.md#deco--one-correlation-for-the-whole-matrix) for one $O(k)$ equicorrelation or [`ew_cov`](covariance-and-moments.md#ew_cov--exponentially-weighted-moments) for fixed-decay correlations. |
| **Inputs & outputs** | `targets` (refuses `features`) → `corr_<a>_<b>`, `loglik`, `coef`, plus `var_<t>` and `zscore_<t>` under `margins="garch"`. |
| **Cost & state** | $O(p k^3)$ per row for $k$ series and $p$ parameters; $O(k^2)$ steady state (+ margin/correlation warm-up buffers). |
| **Decay & window** | `half_life` decays correlation targets `Q_bar`, `N_bar`, and step gain; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight=0`; two-stage startup withholds `below_warm_rows`, `not_converged`, or `not_identified` until LRT and localization pass. |

Use `dcc` on return series whose correlations evolve—or spike during joint sell-offs—for strictly out-of-sample pairwise correlation estimates (portfolio risk, hedge ratios, pair spreads). Each series is standardized by its own GARCH(1,1) margin, matching `garch`. Some series (such as a pegged rate or monthly series) lack conditional variance. If a margin buffer fills its cap without identifying a process, it falls back to a constant-variance margin standardized by the prior returns' root mean square. Its own variance reports null, while pairwise correlations still emit. If that margin later identifies a GARCH process, the correlation stage resets from that row so no fit mixes two standardization regimes. If a margin's retry fails to converge, the correlation pauses learning until the next retry. By default, margin warm-up doubles from `64` rows (reporting no variance), followed by correlation warm-up doubling from `max(64, next_power_of_two(2 k))` rows (reporting no correlation). Afterward, every row emits per-series variances, pairwise correlations, and the joint Gaussian log-density.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dcc), and output fields in [OUTPUTS.md](../OUTPUTS.md#dcc). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `features` (refused). Either `half_life` or `lam` is required (`"inf"` for no decay). Row weights scale likelihood contributions. Rows with weight `0` or any null target emit pre-row fields without learning.

#### The recursion

Let `z_t` be the row's standardized residuals (each return divided by the square root of its pre-row margin variance) and `n_t` their negative parts:

```math
\begin{aligned}
Q_{t+1} &= (1 - \alpha - \beta)\bar{Q} - \gamma \bar{N} + \alpha z_t z_t^\top + \gamma n_t n_t^\top + \beta Q_t \\
R_t &= \mathop{\mathrm{diag}}\nolimits(Q_t)^{-1/2}\, Q_t\, \mathop{\mathrm{diag}}\nolimits(Q_t)^{-1/2} \\
\bar{Q} &\leftarrow \bar{Q} + \frac{w}{W}(z z^\top - \bar{Q}), \qquad \bar{N} \leftarrow \bar{N} + \frac{w}{W}(n n^\top - \bar{N}), \qquad W \leftarrow \lambda W + w
\end{aligned}
```

`R_t` is the correlation matrix reported for row `t`, reverting toward the stream's weighted sample targets `Q̄` and `N̄`. Standard DCC(1,1) fixes `γ = 0`, while `asymmetric=True` enables `γ` to respond to joint negative shocks. With `margins="none"`, targets are treated as already standardized.

**Admissible parameter set.** Parameters stay within `α, β, γ ≥ 0` and `α + β + δ γ ≤ 1 − 10⁻⁴`, where `δ` is the largest eigenvalue of `Q̄^{−1/2} N̄ Q̄^{−1/2}`. This keeps the intercept `(1 − α − β) Q̄ − γ N̄` positive semi-definite, guaranteeing positive definite `Q_t` and valid correlation matrices `R_t`. Under finite fourth moments, it guarantees covariance stationarity because mean and variance recursions carry `β I` and `β² I` (a Student's t margin at `≤ 4` degrees of freedom triggers a one-time warning). Because `Q̄`, `N̄`, and `δ` evolve on every row, parameters pushed outside the set project back before computing the next `Q_t`. Fixed user-supplied parameters project fresh on each row so they recover automatically once targets move back.

#### The update

Each learned row of weight `w` steps parameters along the score of the second-stage quasi-log-likelihood `l_t = −½ (ln |R_t| + z_tᵀ R_t⁻¹ z_t)`, propagating `∂Q` recursively to obtain `∂R`:

```math
\begin{aligned}
r &= \frac{w}{W} \\
H &\leftarrow H + r(I_t - H), & (I_t)_{ij} &= \tfrac{1}{2}\mathop{\mathrm{tr}}\nolimits\!\bigl(R^{-1} \partial R_i\, R^{-1} \partial R_j\bigr) \\
\theta &\leftarrow \mathop{\mathrm{Proj}}\nolimits_H\!\bigl(\theta + r H^{-1} g_t\bigr), & (g_t)_i &= \tfrac{1}{2}\bigl(u^\top \partial R_i\, u - \mathop{\mathrm{tr}}\nolimits(R^{-1} \partial R_i)\bigr), \quad u = R^{-1} z
\end{aligned}
```

`Proj_H` projects onto the admissible set in `H`'s metric, mirroring `garch`. Without decay, `r = 1/(n + N)` after an `N`-row start. Under a finite half-life, `r` floors at `1 − λ` so targets and information forget at the same rate.

**Warm-up start.** After margins open, the first `warm_rows` rows (or `warm_span` clock span) buffer to compute weighted targets `Q̄` and `N̄`. Projected Fisher scoring fits `θ` from a small grid with `Q_1 = Q̄` to machine precision, then replays the buffer to initialize `H`.

**Identification gate.** A start opens only when its buffered sample identifies the correlation recursion:

1. **Well-conditioned target `Q̄`:** `Q̄` must be positive definite with condition number at most `1 / (k ε)`, rejecting constant or collinear series. When `alpha` and `beta` are fixed by the caller, this alone suffices to start.
2. **Sufficient evidence and LRT against constant correlation:** Learned starts require Kish count strictly above `k`, positive definite `H`, and a likelihood-ratio test against constant correlation. The null sets `α = β = 0` (plus `γ = 0` for ADCC). The test spends alpha `0.001 / (j (j + 1))` on try `j`, giving first-try χ² cuts of `15.2` (DCC, two restrictions) and `17.7` (ADCC, three).
3. **Convergence and localization:** The start must reach a projected Newton gain `≤ 10⁻⁶` nats (including boundary optima) and localize its parameters. Explicit `warm_rows`/`warm_span` starts check expected Fisher standard errors at Kish's count: `alpha`, `beta`, and ADCC `δ γ` each at most `1 / (2 √χ²₁(0.999)) ≈ 0.152`. They also require positive shock feedback `α + δ γ` and `SE(ln(1 − P)) ≤ 2`. Default starts (neither given) use conservative Bollerslev-Wooldridge sandwich errors `max(H⁻¹, H⁻¹ J H⁻¹)` (with score outer product `J`) so heavy-tailed streams wait as needed. Their cuts tighten to `max_se ≤ 1 / (4 √χ²₁(0.999)) ≈ 0.076`, `SE(ln(α + δ γ)) ≤ 1 / Φ⁻¹(0.95) ≈ 0.608`, and `SE(ln(1 − P)) ≤ 2`. Using plain cuts on default starts left online estimates `2×`–`7×` farther from full-sample fits, while explicit `warm_rows` keeps plain cuts so short half-lives can still open.

Failed starts retain their buffer and retry once the buffer doubles (up to `max_state_bytes`, then sliding the latest rows indefinitely without clearing). Withheld rows report `not_identified` when failing identification, `below_warm_rows` during warm-up or when short of the optimum, and `not_converged` while a margin's start has not reached its optimum. Under exponential decay, buffer evidence caps at Kish count `≈ (1 + λ)/(1 − λ)` (`289` at `half_life=100`). Choose a half-life several times larger than the sample needed to separate dynamic from constant correlation.

**State size and compute.** Steady state for `k` series takes `32 k² + 96` bytes for learned DCC and `48 k² + 144` for ADCC (`16 k² + 64` and `24 k² + 72` fixed). Each GARCH margin adds `168` bytes (`+17` for constant-variance fallback). Temporary warm-up buffers add `16` bytes per row per series for margins and `8 (k + 2)` bytes per row for correlation up to `max_state_bytes`. Each row takes `O(p k³)` work for `p` parameters (factoring/inverting `R` and forming `R⁻¹ ∂R`).

#### Rows and the clock

**Per-observation recursion.** Like `garch`, `Q_{t+1}` advances once per learned row regardless of elapsed clock gaps. Decay acts on the clock through targets `Q̄`/`N̄`, weight `W`, and step gain `r`, so a clock-based half-life forgets consistently across varying arrival rates. Warm-up accepts row counts (`warm_rows`, `margin_warm_rows`) or clock spans (`warm_span`, `margin_warm_span`, numeric or duration strings such as `"1d"`), warning past half of `max_state_bytes` and refusing at the cap.

**No hard window.** Although targets could run over a window, the online parameter sensitivities and information `H` depend on the full recursive path and cannot remove exiting rows. Use `half_life` to match memory across both targets and parameter tracking.

#### Example

**Recover true DCC(1,1) parameters online.** Simulate two standardized series with `(alpha, beta) = (0.04, 0.93)` over `20,000` rows and compare the learned fit to truth:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Configure true DCC(1,1) parameters and long-run correlation target.
rng = np.random.default_rng(3)
alpha, beta, qbar = 0.04, 0.93, np.array([[1.0, 0.5], [0.5, 1.0]])

# Simulate 20,000 standardized bivariate observations from the DCC recursion.
q, rows = qbar.copy(), []
for _ in range(20_000):
    d = np.sqrt(np.diag(q))
    z = np.linalg.cholesky(q / np.outer(d, d)) @ rng.standard_normal(2)
    q = (1 - alpha - beta) * qbar + alpha * np.outer(z, z) + beta * q
    rows.append(z)

# Persist the simulated series to Parquet.
z = np.array(rows)
pl.DataFrame({"x": z[:, 0], "y": z[:, 1]}).write_parquet("z.parquet")

# Fit DCC online with no decay (already standardized inputs).
model = rp.spec.dcc("c", targets=["x", "y"], margins="none", half_life="inf")
bank = rp.ModelBank([model])
bank.fit(pl.scan_parquet("z.parquet"))

# Inspect fitted alpha and beta against ground truth.
coef = {row["term"]: row["coef"] for row in bank.coef().iter_rows(named=True)}
print(f"alpha: true 0.04, found {coef['alpha']:.2f}")
print(f"beta: true 0.93, found {coef['beta']:.2f}")
```

```text
alpha: true 0.04, found 0.04
beta: true 0.93, found 0.93
```

#### See also

Related correlation and volatility models:

- [`garch`](#garch--how-large-will-the-next-return-be): single-series conditional variance.
- [`deco`](covariance-and-moments.md#deco--one-correlation-for-the-whole-matrix): single average equicorrelation across many series in `O(k)` per row.
- [`ew_cov`](covariance-and-moments.md#ew_cov--exponentially-weighted-moments): fixed-decay pairwise correlations without fitting recursion parameters.

#### Notes

**First-order parity with offline two-stage MLE.** With gain `1/W` from an MLE start, `dcc` agrees to first order with Engle's offline second-stage estimator (sample-mean targets, scipy SLSQP, sandwich standard errors). Across `50` simulated `10,000`-row streams in six setups (`2` and `3` series, DCC and ADCC, normal and `t(5)`), all parameters fell within `2` standard errors (`≤ 1.17` normal, `≤ 1.95` `t(5)`). Median second-half correlation-path gap stayed at or below `0.017`. With GARCH margins against `arch`'s margins plus the same second stage, `10` streams across two forms stayed within `1.2` standard errors.

**Two-stage separation.** As in standard two-stage DCC, margin estimation error is not propagated into the correlation quasi-likelihood, and each margin uses `garch` unchanged.

**Correlation targeting (Engle vs. cDCC).** `dcc` uses Engle's (2002) correlation targeting, setting `Q̄` to the weighted sample mean of `z zᵀ`. Under the DCC recursion that mean estimates the average correlation `E[R_t]` rather than the long-run `E[Q_t]`, because `R_t` rescales `Q_t` to a unit diagonal (Aielli 2013). One-step correlations move by less than `0.01` even under high persistence, though fitted parameters and `Q̄` reflect Engle's targeting rather than Aielli's cDCC.

### `realized` — how much did it move, and did it jump?

*API:* [`rheon.spec.realized`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.realized) — *Rust:* [`realized.rs`](../../crates/rheon-core/src/realized.rs) — *Outputs:* [fields](../OUTPUTS.md#realized)

One-pass realized volatility (realized variance, bipower variation, tripower variation) paired with Barndorff-Nielsen-Shephard and Lee-Mykland jump tests for each return series.

| property | specification |
|---|---|
| **Use when** | You decompose return movement into continuous diffusion vs. price jumps (`RV`, `BV`, `TV`, `TQ`, BNS ratio test, and per-row Lee-Mykland jump flags); use [`power_variation`](#power_variation--power-variation-and-kernel-weighted-autocovariance) for custom terms. |
| **Inputs & outputs** | `targets` (refuses `features`) → `rv_<t>`, `bv_<t>`, `tv_<t>`, `tq_<t>`, `bns_<t>`, `lm_<t>`, `lm_jump_<t>`. |
| **Cost & state** | $O(1)$ per row per target; 160 B per target (or $16 + 56m$ B per row in a window within `max_state_bytes`). |
| **Decay & window** | `half_life` decays sums (default); supports exact `window_rows` and `window_size` when `half_life=inf`. |
| **Warm-up & gates** | Default `min_weight=0`; gaps past `gap_cap` and session boundaries flush consecutive-return lag buffers. |

Use `realized` on sampled log returns to decompose total movement into continuous diffusion versus price jumps. Realized variance (`RV`) captures all moves, while bipower (`BV`) and tripower (`TV`) variation isolate the continuous component so `RV − BV` measures the jump contribution. The Barndorff-Nielsen-Shephard ratio test (`bns`) detects whether any jump occurred within the active span, while Lee and Mykland's statistic (`lm`) tests whether the current row's return itself is a jump against prior spot volatility. Each target runs independently. Combine `session` with `session_gap="reset"` to measure per-session totals, or use a window or half-life to track recent activity.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.realized), and output fields in [OUTPUTS.md](../OUTPUTS.md#realized). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `features` (refused). Row weights scale return counts, while zero-weight rows do not advance clocks or enter products. Null returns are per target and bridge products across the skipped row to that target's previous present return. Gaps past `gap_cap` and session boundaries still decay sums as usual, but flush lag buffers (including Lee-Mykland's window) so no consecutive-return product spans across a gap or session boundary (`Σ_{j≥2}` within each session). Setting `session_gap="reset"` resets every sum at each new session.

#### The measures

For `n` returns `r_j`, let `a_j = |r_j|` and `μ_p = E|Z|^p` for standard normal `Z` (Barndorff-Nielsen and Shephard 2004, 2006, and Lee and Mykland 2008):

```math
\begin{aligned}
\text{RV} &= \sum r_j^2 \\
\text{BV} &= \mu_1^{-2}\,\frac{\sum w_j}{\sum_{j \ge 2} w_j} \sum_{j \ge 2} w_j a_j a_{j-1}, & \mu_1^{-2} &= \frac{\pi}{2} \\
\text{TV} &= \mu_{2/3}^{-3} \sum_{j \ge 3} (a_j a_{j-1} a_{j-2})^{2/3} \\
\text{TQ} &= n\, \mu_{4/3}^{-3} \sum_{j \ge 3} (a_j a_{j-1} a_{j-2})^{4/3} \\
\text{bns} &= \frac{\sqrt{n}\,(1 - \text{BV}/\text{RV})}{\sqrt{\vartheta \max(1,\; \text{TQ}/\text{BV}^2)}}, & \vartheta &= \frac{\pi^2}{4} + \pi - 5 \\
\text{lm} &= \frac{r_i}{\sigma_i} && \bigl(\sigma_i^2 = \text{mean of } a_j a_{j-1} \text{ before row } i\bigr)
\end{aligned}
```

`RV` estimates integrated variance plus squared jumps, whereas `BV` and `TV` isolate integrated variance alone. Under no jumps, `bns` is asymptotically standard normal, turning large and positive when jumps occur. Similarly, `√(2/π) · lm` approaches standard normal once `σ_i` averages enough prior products (following a Student's t with few degrees of freedom early on). Every output except `lm` and `lm_jump` uses strictly prior returns, so each row's return enters only its own jump test statistic and never the baseline volatility it is tested against.

**Bipower weight-ratio factor.** `BV` sums one product fewer than there are returns, so `realized` multiplies bipower variation by `NW / PW` in both `bv` and `bns`. In an equal-weight window of `W` returns this ratio equals `W / (W - 1)` (Huang and Tauchen 2005), removing the `+1.28 / sqrt(W)` upward finite-sample bias in windows and early rows while approaching `1` after many half-lives. Tripower terms (`TV` and `TQ`) carry no finite-sample multiplier. See [Tested against](#tested-against) for exact conversion factors against libraries with other conventions.

**Zero returns and uneven spans.** Every zero return zeros out two adjacent bipower products while leaving `RV` unchanged, biasing `bv` downward and pushing `bns` toward false jump rejections. Represent stale or non-trading intervals as `null` (or omit unchanged rows) rather than `0.0` returns. Uneven sampling spans also slightly depress `bv` relative to `rv` by the geometric-to-arithmetic mean ratio of adjacent step spans.

**Window boundary counts.** A window of `W` returns contains `W - 1` adjacent pairs and `W - 2` adjacent triples, keeping every product inside the window only while all contributing returns remain inside.

**Effective count `n`.** `bns` and the jump flag use Kish's effective count `n = (Σ w)² / Σ w²` over active return weights (equal to the row count under unit weights and no decay). `TQ` scales instead by total weight `Σ w` so `TQ/BV² = 1` under constant volatility at any weights. Because `1 - BV/RV` has null variance `ϑ Σ w² / (Σ w)² = ϑ / n`, `bns` stays calibrated under exponential decay. Across `20,000` simulated null streams at `half_life=100`, its standard deviation stayed within `0.035` of `1` with `1%` rejection rate between `0.008` and `0.016`. Raw sums scale linearly with weights, whereas `n`, `bns`, and the jump flags are scale-invariant.

**Lee-Mykland jump flag.** Tests the maximum `|lm|` across `n` returns at family-wise significance `lm_alpha` (default `0.01`):

```math
\begin{aligned}
C_n &= \frac{\sqrt{2 \ln n}}{c} - \frac{\ln\pi + \ln\ln n}{2 c \sqrt{2 \ln n}}, & S_n &= \frac{1}{c \sqrt{2 \ln n}}, & c &= \sqrt{\frac{2}{\pi}} \\
p_n &= 2\,\bar{\Phi}\!\bigl(c(C_n + S_n \beta^*)\bigr), & \beta^* &= -\ln\!\bigl(-\ln(1 - \text{lm\_alpha})\bigr) \\
\text{lm\_jump} &= \Bigl[2\, P(t_\nu > c \lvert \text{lm} \rvert) < p_n\Bigr], & \nu &= \frac{2 m}{\pi^2 / 4 + \pi - 3}
\end{aligned}
```

The asymptotic threshold `C_n + S_n β*` assumes known spot variance `σ_i²`, corresponding to per-row level `p_n` for normal `c · lm`. Here `σ_i²` averages `m` weighted adjacent products (Kish's count), each carrying relative variance `π²/4 + π - 3` (including adjacent-pair covariance). Satterthwaite's approximation therefore models `c · lm` as Student's t with `ν` degrees of freedom, converging to the asymptotic test as `m` grows. Without this finite-sample adjustment, jump-free `400`-return streams triggered false flags on `20%`–`25%` of runs (`260×` nominal size at `K = 10`). With the Student's t threshold, false-flag rates match the nominal `1%` level. Setting `lm_window_rows = K` computes `σ_i` exclusively from the target's `K - 1` preceding returns (the paper's local window). Omitting it reuses the active decay or window.

#### The forms

`realized` supports four memory modes:

- **One pass** (`half_life = inf`): cumulative measures over every return seen so far.
- **Exponential decay** (`half_life`): default mode, decaying each term by `0.5 ** (Δclock / half_life)`.
- **Row window** (`window_rows`): last `W` positive-weight rows, using `16 + 56 m` bytes per row for `m` targets (validated upfront against `max_state_bytes`, reporting the maximum fitting window on refusal).
- **Clock window** (`window_size`): rows within the trailing clock span (`closed` governs exact-boundary rows), monitored dynamically against `max_state_bytes` (warning once past half, refusing before exceeding).

Hard windows require `half_life = inf` because they forget by eviction rather than decay. Without a window, fixed state takes `8 + 160 m` bytes per group at any stream length.

#### Tested against

All measures and both jump tests are verified against R's `highfrequency` (`rRVar`, `rBPCov`, `rMPVar`, `rTPQuar`, `BNSjumpTest`, `intradayJumpTest`) and `yuima` (`bns.test`), with `RV` and `BV` verified against Python's `hfvol`. Tests span simulated paths (with and without planted jumps) alongside Binance BTCUSDT minute bars and ETCUSDT trades. Adjusting for `realized`'s `N/(N-1)` bipower weight ratio, `highfrequency`'s `N/(N-2)` tripower factor, and `yuima`'s `n + 1` price-count convention, every measure matches within a few ulps and every test agrees to floating-point rounding. `intradayJumpTest` matches `√(2/π) · lm` under `dontIncludeLast = TRUE` (excluding the current return from its own spot variance, unlike its default).

#### See also

Related volatility and covariance models:

- [`rcov`](covariance-and-moments.md#rcov--a-blocks-realized-covariance-robust-to-noise): block-level realized covariance robust to microstructure noise.
- [`garch`](#garch--how-large-will-the-next-return-be): parametric conditional variance fitted to return clustering.

### `power_variation` — power variation and kernel-weighted autocovariance

*API:* [`rheon.spec.power_variation`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.power_variation) — *Rust:* [`power_variation.rs`](../../crates/rheon-core/src/power_variation.rs) — *Outputs:* [fields](../OUTPUTS.md#power_variation)

One-pass multipower return variations and kernel-weighted autocovariances—the composable primitives underlying realized volatility and HAC variance estimators.

| property | specification |
|---|---|
| **Use when** | You want composable multipower variations, flat-top or centered realized kernels, HAC long-run variance, or multi-scale subsampled sums; use [`realized`](#realized--how-much-did-it-move-and-did-it-jump) for standard jump tests. |
| **Inputs & outputs** | `targets`, `terms` dict (refuses `features`) → `<term>_<t>`, `n_kish_<t>`. |
| **Cost & state** | $O(H)$ per kernel term ($O(1)$ per multipower term); bounded by lag depth, subsampling scale, and optional window ring. |
| **Decay & window** | `half_life` decays sums; supports exact `window_rows` and `window_size` when `half_life=inf`. |
| **Warm-up & gates** | Default `min_weight=0`; retains a window term only while all contributing returns sit inside the window. |

Use `power_variation` when you need custom multipower or kernel-weighted return sums, or want to combine several scales downstream in Polars. Each named entry in `terms` defines an output column:

- **Multipower terms** (`powers`): sums of products of powers of consecutive absolute returns (oldest first), such as `[2]` for realized variance, `[1, 1]` for bipower variation, or `[4/3, 4/3, 4/3]` for tripower quarticity. Setting `normalize` scales each sum by `W^(Σp/2 - 1) / Π μ_p` (Barndorff-Nielsen and Shephard's multipower variation), where `W` is the total return weight (`n` at unit weights with no decay).
- **Kernel terms** (`kernel`, `bandwidth`): `Σ_j [r_j² + 2 Σ_h c_h r_j r_{j-h}]` through lag `H` using Bartlett (Newey-West), Parzen, Tukey-Hanning, or rectangular weights `c_h = k(h/(H + 1))`. Setting `flat_top` assigns full weight to lag `1` via `c_h = k((h - 1)/H)` for flat-top realized kernels that cancel bid-ask bounce. Setting `center` centers returns about their mean, returning the weighted HAC long-run variance multiplied by `W`. Divide by `weight_sum_<t>` (`emit_target_weight=True`) instead of `n_kish`: under decay, `W = 1/(1 - λ)` whereas `n_kish = (1 + λ)/(1 - λ)` is roughly twice as large (both equal `n` at unit weights without decay).
- **Multi-scale subsampling** (`scale = K`): applies either term type to `K`-step overlapping returns averaged across all `K` offset grids (divided by `K`). Combining two scales yields two-scale realized variance `sub_K - (n̄_K / n̄_J) sub_J`, with `n̄_K = (n - K + 1) / K`. Here `n` is the unweighted return count without decay (or total weight `W` under weights or decay).

Every target emits `n_kish` (`(Σ w)² / Σ w²`, equal to row count at equal weights) beside its terms. No term includes small-sample adjustments such as `n/(n - h)` or `realized`'s `NW / PW` bipower weight-ratio factor—apply any convention in Polars afterward (multiplying normalized `[1, 1]` by `NW / PW` reproduces `realized`'s `bv`). As in `realized`, represent stale intervals as `null` rather than `0.0` returns so zero returns do not zero out adjacent multipower products. Memory modes match `realized`: cumulative (`half_life=inf`), exponential decay, row window (validated against `max_state_bytes` upfront), or clock window (validated live), retaining a term in a window only while all contributing returns remain inside. Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.power_variation).

### `dist_fit` — what values will the target take?

*API:* [`rheon.spec.dist_fit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dist_fit) — *Rust:* [`dist_fit.rs`](../../crates/rheon-core/src/dist_fit.rs) — *Outputs:* [fields](../OUTPUTS.md#dist_fit)

Exponentially weighted maximum-likelihood distribution fitting per target, reporting out-of-sample quantiles, expected shortfall, probability integral transforms, and log scores.

| property | specification |
|---|---|
| **Use when** | You want parametric streaming densities (normal, Student's t, skewed t, GED, Johnson's SU, NIG, lognormal, gamma, or Weibull) emitting quantiles, expected shortfall, PIT, and log scores; use [`tdigest`](#tdigest--where-do-this-columns-quantiles-stand) or [`ddsketch`](#ddsketch--how-large-are-this-columns-quantiles-and-tails) for nonparametric quantiles. |
| **Inputs & outputs** | `targets` (refuses `features`) → `loc_<t>`, `scale_<t>`, family shape fields, `q<p>_<t>`, `es<p>_<t>`, `pit_<t>`, `log_score_<t>`, `withheld_reason_<t>`. |
| **Cost & state** | $O(1)$ Welford step for normal, lognormal and gamma; proximal/Fisher Newton step for the other families and under `resolution`; 32–368 B/target (+ start buffer). |
| **Decay & window** | `half_life` decays moments and likelihood weights; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight=0`; per-target `withheld_reason_<t>` reports `no_weight`, `degenerate_variance`, `not_converged`, `shape_unidentified`, or `infinite`. |

Use `dist_fit` to track the full distribution of each target rather than just its mean—for risk bands, value at risk (VaR), expected shortfall (ES), and per-row surprise scoring. Supported families are normal, Student's t, Hansen's skewed t, generalized error distribution (GED), Johnson's SU, normal inverse Gaussian (NIG), and three positive-support families: lognormal, gamma, and Weibull. With `resolution` set, every family fits the interval likelihood of bins of that width instead of the continuous density. Each target is fitted independently, emitting pre-row `loc`, `scale`, requested `quantiles`, lower-tail expected shortfalls (`es_levels`), `pit`, and `log_score` before learning the row.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dist_fit), and output fields in [OUTPUTS.md](../OUTPUTS.md#dist_fit). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `features`, which `dist_fit` refuses. Row weights scale likelihood terms. Zero-weight rows emit pre-row fields without advancing clocks or learning. Null targets skip learning while decaying that target's weight, so `min_weight` enforces each target's present-row weight floor.

#### The fit

For each target with row weight `w` and decay `λ = 0.5^(Δ / half_life)` over elapsed clock `Δ`, the normal family tracks weighted moments via Welford's centered mean recursion:

```math
\begin{aligned}
W' &= \lambda W + w, & a &= \frac{\lambda W}{W'}, & b &= \frac{w}{W'} \\
d &= y - m, & m' &= m + b d, & c' &= a c + a b d^2
\end{aligned}
```

This yields the exact weighted normal MLE `loc = m` and `scale = √c` without degrees-of-freedom adjustment, matching `scipy.stats.norm.fit`. Fixing `floc` centers moments on `y − floc` and sets `scale = √(c + m²)`. From `loc`, `scale`, standard normal CDF `Φ`, and density `φ`:

```math
\begin{aligned}
q_p &= \text{loc} + \text{scale} \cdot \Phi^{-1}(p) \\
\text{es}_\alpha &= \mathbb{E}[y \mid y \le q_\alpha] = \text{loc} - \text{scale} \cdot \frac{\phi(\Phi^{-1}(\alpha))}{\alpha} \\
z &= \frac{y - \text{loc}}{\text{scale}}, \qquad \text{pit} = \Phi(z), \qquad \text{log\_score} = -\ln \text{scale} - \tfrac{1}{2}\ln(2\pi) - \tfrac{1}{2} z^2
\end{aligned}
```

A target withholds all outputs when it has zero weight (`no_weight`), falls below `min_weight` (`min_weight`), or has constant observations giving zero scale (`degenerate_variance`), reporting the cause in `withheld_reason_<t>`.

Individual outputs can exceed floating-point range even when a fit is valid. Examples include normal `log_score` where `½ z²` overflows `f64`, Student's t expected shortfall at `df = 1` (`−∞` tail mean), or extreme quantile levels near `0` or `1`. Such fields emit null with `withheld_reason_<t>` set to `infinite`, while the remaining fields still report. Heavy-tailed families (t, skewed t, Johnson's SU, NIG) decay polynomially or exponentially in `|z|` and keep finite log scores at any magnitude.

Normal-family state takes `32` bytes per target (weight, compensated mean, and second moment) alongside shared weight and clock, independent of stream length or requested levels.

#### Student's t

`family="t"` fits Student's t in `scipy.stats.t` parameterization (`loc`, `scale`, and `df_<t>` after `scale_<t>`), where standard deviation is `scale √(df/(df − 2))` for `df > 2`. The tail parameter steps on `η = 1/df` between `0` (normal) and `1` (Cauchy). With `z = (y − loc)/scale` and `u = η z²`:

```math
\log f(y) = -\ln B\!\left(\frac{\text{df}}{2},\; \frac{1}{2}\right) - \frac{1}{2}\ln \text{df} - \ln \text{scale} - \frac{1 + \eta}{2\eta}\ln(1 + u)
```

Because Student's t has no exact one-pass running moments, the model buffers initial rows (`16` bytes/row) and runs weighted Fisher scoring from the weighted median, MAD, and `η = 0`. The start opens once `ln scale` reaches standard error `≤ 1/4` and the `95%` ellipsoid `χ²_p(0.95) Σω²/W²` lies inside the quadratic trust radius `0.2`. That takes `30`–`40` equal-weight rows (more under heavy tails, fast decay, or uneven weights). Starting from sample moments fails under heavy tails or single outliers. After handoff, the buffer is freed and each row of weight `w` maximizes the exact row log-density regularized by the prior expected information `I` over `θ = (loc, ln scale, η)`:

```math
\theta' = \arg\max_\theta \left[ w \log f(y;\, \theta) - \frac{1}{2} W (\theta - \theta_{\text{prev}})^\top I(\theta_{\text{prev}})(\theta - \theta_{\text{prev}}) \right]
```

Solving this proximal step by Newton keeps outliers bounded, whereas a raw score step grows as `z⁴` in `η`. Against scipy's weighted MLE, the online fit stays within `0.2%` in `loc` and `scale` and `0.01` in `η`.

Quantiles, shortfall, `pit`, and `log_score` evaluate the regularized incomplete beta function. Two extra gates withhold unreliable fits:

- **`not_converged`**: withholds all fields while recent rows learned since the last large parameter shift hold under half the total weight or carry a non-zero mean score beyond sampling noise. Under stationary decay, recovery takes one half-life. After a regime change, older rows pull against the new law until they decay out. On `t(4)` returns (`half_life=1,000`), `1.5×`, `2×`, and `4×` scale jumps cleared in `1.6`, `3.5`, and `4.8` half-lives (`3.0`–`3.5` at `half_life=250`), with scipy's decayed MLE within `4%` of the bound.
- **`shape_unidentified`**: withholds tail-dependent fields while a boundary Wald test (`½χ²₀ + ½χ²₁` at `η = 0`) cannot distinguish the tail from normal, still reporting normal-MLE `loc` and `scale`. On genuinely normal `3,000`-row streams, `18` of `20` ended in `shape_unidentified`, signaling that `family="normal"` fits better.

State adds `136` bytes per target beyond the normal state (plus the temporary start buffer).

#### Hansen's skewed t

`family="skewt"` fits Hansen's (1994) skewed t in `arch`'s `SkewStudent` parameterization: `loc` is the mean, `scale` the standard deviation, `df > 2` (`df_<t>`) the tail weight, and `lambda` (`lambda_<t>`, between `−0.99` and `0.99`) the skew. Setting `λ = 0` recovers the symmetric t, while positive `λ` lengthens the right tail. With `z = (y − loc)/scale`:

```math
\begin{aligned}
c &= \frac{\Gamma\bigl((\text{df} + 1)/2\bigr)}{\sqrt{\pi (\text{df} - 2)}\,\Gamma(\text{df}/2)}, & a &= 4 \lambda c \frac{\text{df} - 2}{\text{df} - 1}, & b &= \sqrt{1 + 3\lambda^2 - a^2} \\
x &= b z + a, & q &= \begin{cases} 1 - \lambda, & x < 0 \\ 1 + \lambda, & x \ge 0 \end{cases} \\
\log f(y) &= \ln b + \ln c - \ln \text{scale} - \frac{\text{df} + 1}{2}\ln\!\left(1 + \frac{(x / q)^2}{\text{df} - 2}\right)
\end{aligned}
```

Here `x` is a unit-variance split t (left half scaled by `1 − λ`, right half by `1 + λ`), standardized by its mean `a` and standard deviation `b`. Online steps use the same proximal step with closed-form expected information over `θ = (loc, ln s, η, λ)`, where `η = 1/df` runs from `0` to `1/2.05`. Stepping inner scale `s = scale √(1 − 2η)` avoids the near-collinear ridge between `ln scale` and `η` near `df = 2`.

Buffered warm-up starts from normal (`η = λ = 0`) and opens once `ln scale` and `λ` reach standard error `≤ 1/4` inside the trust radius (`40`–`50` equal-weight rows). Moment starts from `λ₀ = 0` drifted near the skew boundary for multiple half-lives. At boundary optima (`|λ| = 0.99`), local information inflates by `1/(1 − |λ|)` and understates error ~`7×`. That previously let `30`-row `t(5)` (`λ = 0.3`) starts lock onto the boundary and stay `not_converged` past `6,000` rows. Boundary starts therefore validate precision via the one-sided `95%` profile-likelihood interval (`χ²₁(0.95)/2` drop), requiring it to sit within `1.96 · 1/4` of the edge and inside the trust radius.

Quantiles, shortfall, `pit`, and `log_score` map onto each half of `x`, and `not_converged` behaves like Student's t. `shape_unidentified` withholds shape fields whenever a joint Wald test of `(η, λ) = (0, 0)` falls below `5.1384`. Because `η = 0` sits on the boundary while `λ = 0` is interior, the null law is `½χ²₁ + ½χ²₂` whose `95%` quantile is `5.1384`. A detected skew with normal tail reports `df = inf`. Against `arch`'s density maximized by scipy, fits stay within `0.5%` of `scale` in `loc`, `2%` in `scale`, `0.011` in `η`, and `0.005` in `λ`. State adds `192` bytes per target plus the start buffer.

#### The generalized error distribution

`family="ged"` fits the generalized error distribution in `scipy.stats.gennorm` form: `loc`, density `scale`, and `nu_<t>` for shape `ν ∈ [0.55, 200]`. Here `ν = 2` is normal, `ν = 1` is Laplace, and standard deviation is `scale √(Γ(3/ν)/Γ(1/ν))`. With `z = (y − loc)/scale`:

```math
\log f(y) = \ln \nu - \ln 2 - \ln \text{scale} - \ln \Gamma(1 / \nu) - \lvert z \rvert^\nu
```

Because `|z|^ν` follows a Gamma(`1/ν`) law, scores and expected information have closed forms. Online estimation runs Fisher scoring over `θ = (loc, ln scale, ν)` from a buffered start initialized at `ν = 2`, reporting once rows learned since the last anchor carry at least half the total weight. At `ν ≤ 1`, the cusp at `z = 0` yields a subgradient interval, so steps stopping on the cusp contribute their active first-order subgradient to the convergence check. A Wald test of `ν = 2` (`χ²₁`, threshold `3.8415`) gates shape reporting via `shape_unidentified`. State adds `136` bytes per target.

#### Johnson's SU and the normal inverse Gaussian

`family="johnsonsu"` (`scipy.stats.johnsonsu`) and `family="nig"` (`norminvgauss`) share scipy's `loc` and `scale` conventions, adding skew `γ` and tail `δ ∈ [0.25, 100]` (`gamma_<t>`, `delta_<t>`) for Johnson's SU or tail `a` and skew `b` (`a_<t>`, `b_<t>`, `|b| < a`) for NIG. With `z = (y − loc)/scale`, `q = √(1 + z²)`, and `ζ = √(a² − b²)`:

```math
\begin{aligned}
\texttt{johnsonsu:}\quad u &= \gamma + \delta \mathop{\mathrm{asinh}}\nolimits(z) \sim \mathcal{N}(0, 1), & f(y) &= \frac{\delta}{\text{scale} \cdot \sqrt{2\pi}\sqrt{1 + z^2}} \exp\!\left(-\frac{u^2}{2}\right) \\
\texttt{nig:}\quad f(y) &= \frac{a K_1(a q)}{\pi \cdot \text{scale} \cdot q} \exp(\zeta + b z)
\end{aligned}
```

Both approach the normal only in the limit (`δ → ∞`, `a → ∞`) rather than at an interior point. Because normal streams have no interior maximum, both families first run a one-sided Jarque-Bera score test `n (S²/6 + max(K, 0)²/24)` (`½χ²₁ + ½χ²₂`, threshold `5.1384`) over weighted skewness `S`, excess kurtosis `K`, and Kish size `n`. Until it rejects, output reports `shape_unidentified` with normal `loc` and `scale`, and buffered starts wait for rejection.

Both step in orthogonalized coordinates (`(mean, ln sd, skew, ln tail)`, using `asinh(b/ζ)` and `ln ζ` for NIG) rather than scipy's coupled coordinates, preventing ordinary rows near normality from throwing the fit along a ridge. Expected information uses quadrature for both families. Johnson's SU has closed-form quantiles `q_p = loc + scale sinh((Φ⁻¹(p) − γ)/δ)` and shortfalls. NIG integrates its density by Gauss-Legendre quadrature in `asinh z`, switching to direct log-tail integration near `10⁻⁹` tails (preserving accuracy down to `10⁻³⁰⁰` within `10⁻¹⁵` of 30-digit references) and reporting `level_not_converged` if a quantile solve fails tolerance. State adds `288` bytes per target plus the start buffer (capped at the target's share of `max_state_bytes` on normal streams that never reject).

#### Positive families (`lognormal`, `gamma`, `weibull`)

`family="lognormal"`, `"gamma"` and `"weibull"` fit distributions on `y > floc`, with the lower bound `loc = floc` fixed (`0.0` when `floc` is omitted). Each follows scipy's parameterization with `floc` given (`scipy.stats.lognorm`, `scipy.stats.gamma`, `scipy.stats.weibull_min`):

- **`lognormal`** writes `loc_<t>` (`floc`), `scale_<t>` (`exp(μ)`) and `s_<t>` (the standard deviation of `ln(y − floc)`). Because `ln(y − floc)` is normal, the weighted maximum-likelihood fit uses normal's Welford recursion on `ln(y − floc)`: exact in one pass, with no start buffer (`32` bytes per target). Quantiles are `floc + exp(μ + s Φ⁻¹(p))`, and lower expected shortfall is `floc + exp(μ + ½ s²) Φ(Φ⁻¹(α) − s) / α`, read through the normal Mills ratio in the deep left tail so it does not underflow.
- **`gamma`** writes `loc_<t>` (`floc`), `scale_<t>` (`mean(y − floc) / a`) and `a_<t>` (the shape). It keeps two Welford states, on `x = y − floc` and on `ln x` (`64` bytes per target, no start buffer), and solves the one-dimensional likelihood equation `ln a − ψ(a) = ln(mean x) − mean(ln x)` by safeguarded Newton in `1/a`. Quantiles invert the regularized incomplete gamma function, and lower expected shortfall is `floc + a · scale · P(a + 1, z_α) / α` at the standardized quantile `z_α`.
- **`weibull`** writes `loc_<t>` (`floc`), `scale_<t>` and `c_<t>` (the shape). It has no one-pass maximum-likelihood fit, so it steps `θ = (ln scale, ln c)` as Student's t steps its coordinates: a buffered start, then one proximal Newton step per row. Its expected information is closed (`c²`, `−c(1 − γ_E)` and `π²/6 + (1 − γ_E)²`), and it has the same `not_converged` check (`160` bytes per target, plus the start buffer until the start). Quantiles and `pit` are closed (`floc + scale (−ln(1 − p))^(1/c)` and `1 − exp(−((y − floc)/scale)^c)`), and lower expected shortfall reads the regularized incomplete gamma function.

**Rows outside the support.** A learning call (`fit_predict`, `update`) refuses a row of positive weight whose target is `y <= floc` (`y < floc` under `resolution`) before any stream steps, so the bank is left as it was. The error names the row and both remedies: set `floc` below the data, or give the row weight `0` to predict it without learning it. Rows of weight `0` and `ModelBank.predict` are never refused. Out of support they emit `pit = 0.0` and a null `log_score` with `withheld_reason_<t>` set to `infinite`.

#### Tied values and lattice `resolution`

Without `resolution`, every family fits a continuous density to the target values. When at least half the buffered rows share one value, as on coarse tick grids or zero-inflated series, the median absolute deviation is zero, and the start falls back to the scaled mean absolute deviation once Kish's effective count passes four. On a point mass large enough that a continuous density's likelihood grows without bound as the scale approaches zero (such as Student's t with more than half the weight at one point), the fit stays withheld as `not_converged` rather than collapsing.

When the values lie on a grid of step `h`, give `resolution=h` (finite and positive). Each row then stands for the bin `[y − h/2, y + h/2]`, and every family maximizes the weighted interval likelihood:

```math
\sum_i \omega_i \ln\bigl(F(y_i + h/2) - F(y_i - h/2)\bigr)
```

The lower edge clamps at `floc` on the positive families, so `y = floc` is legal and carries the boundary bin's probability `F(floc + h/2)`. In the upper half the difference is taken of the survival function so it does not cancel. Under `resolution`:

- `pit_<t>` is the mid-PIT `½(F(y − h/2) + F(y + h/2))`.
- `log_score_<t>` is the bin's log probability `ln(F(y + h/2) − F(y − h/2))`, which is not comparable with a continuous fit's log density (compare `log_score` only between fits with the same `resolution`).
- `quantiles` and `es_levels` stay on the continuous scale of the fitted law.
- The interval likelihood has no one-pass solution, so `normal`, `lognormal`, and `gamma` use the buffered start and proximal steps that `weibull` uses.

The expected information of a coarse grid sums over its bins, so a family without a closed form evaluates that sum on every row. Student's t on a grid of step `2.0` took about `1.7 ms` per row on x86-64, over a hundred times its continuous fit. Where `h` is below `0.15` of the scale, the continuous information is used because the grid changes it by under half a percent.

#### Example

**Recover distribution parameters and a 5% quantile online.** Fit a normal model to `20,000` draws from `N(5, 2²)` and inspect the final pre-row output:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 20,000 draws from N(5, 2^2).
rng = np.random.default_rng(7)
y = 5.0 + 2.0 * rng.standard_normal(20_000)
pl.DataFrame({"y": y}).write_parquet("levels.parquet")

# Fit an exponentially weighted normal distribution with a 5,000-row half-life.
fit = rp.spec.dist_fit("d", targets=["y"], quantiles=[0.05], half_life=5_000.0)
out = rp.ModelBank([fit]).fit_predict(pl.read_parquet("levels.parquet")).unnest("d")

# Inspect the final row's pre-row loc, scale, and 5% quantile.
last = out.row(-1, named=True)
print(f"loc {last['loc_y']:.2f}, scale {last['scale_y']:.2f}, q0.05 {last['q0.05_y']:.2f}")
```

```text
loc 4.99, scale 1.98, q0.05 1.74
```

#### See also

Related moment and volatility models:

- [`ew_cov`](covariance-and-moments.md#ew_cov--exponentially-weighted-moments): joint weighted moments and covariances across multiple columns.
- [`garch`](#garch--how-large-will-the-next-return-be): conditional variance driven by volatility clustering rather than a fixed decay.

#### Notes

**Exact parity with weighted two-pass fits.** Normal `loc` and `scale` match statsmodels' `DescrStatsW` with `ddof=0` under irregular clocks, unequal weights, and levels from `0` to `−1,000` within `10⁻¹⁵` relative error.

**Tail misspecification check.** Under `family="normal"`, expected shortfall moves solely with `loc` and `scale`. Heavy-tailed series produce shortfalls beyond the normal formula, which appears diagnostically as excess `pit` values clustered near `0` and `1`.

### `tdigest` — where do this column's quantiles stand?

*API:* [`rheon.spec.tdigest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.tdigest) — *Rust:* [`tdigest_model.rs`](../../crates/rheon-core/src/tdigest_model.rs) — *Outputs:* [fields](../OUTPUTS.md#tdigest)

Streaming quantiles and tail means (value at risk and expected shortfall) per target from a merging t-digest with uniform rank accuracy, evaluated strictly from prior rows.

| property | specification |
|---|---|
| **Use when** | You track nonparametric quantiles and tail means on signed or zero-centered columns with uniform rank accuracy; use [`ddsketch`](#ddsketch--how-large-are-this-columns-quantiles-and-tails) when you need hard windows or relative value accuracy. |
| **Inputs & outputs** | `targets`, `quantiles` (refuses `features`) → `q<level>_<t>`, `es<level>_<t>`. |
| **Cost & state** | $O(\delta \log \delta)$ buffer merge per read; ~14.5 KB per target at `compression=100`, fixed across stream length. |
| **Decay & window** | `half_life` or `lam` (rows or clock; none by default) scales every centroid's weight; refuses `window_rows` and `window_size`. |
| **Warm-up & gates** | Default `min_weight=0`; levels outside `[1/(n+1), n/(n+1)]` withhold `level_beyond_sample`. |

Use `tdigest` for signed or zero-centered columns—returns, residuals, spreads—where relative-error sketches lose precision near zero. Each target maintains an independent digest per group. Without a half-life `tdigest` accumulates all history; with `half_life` or `lam` it forgets, each row weighing `0.5 ** (age / half_life)`. When you need quantiles over a hard window of rows or of the clock, use [`ddsketch`](#ddsketch--how-large-are-this-columns-quantiles-and-tails).

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.tdigest), and output fields in [OUTPUTS.md](../OUTPUTS.md#tdigest). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `features` (refused). `tdigest` refuses hard windows: a merged centroid cannot subtract a row that leaves. Row weights set centroid mass—uniform rescaling affects only `weight_sum`—and zero-weight or null rows emit pre-row fields without updating the digest.

#### The update

Each target `t` maintains a merging t-digest `D_t` (Dunning and Ertl 2019, scale function `k(q) = δ/(2π) asin(2q − 1)`), total weight `W_t`, and squared weight sum `S_t`. On a row of weight `w` and value `y`:

```math
\begin{aligned}
q_{p,t} &= D_t.\mathop{\mathrm{quantile}}\nolimits(p) && \text{(read first from prior rows)} \\
\text{es}_{p,t} &= \text{partial mass mean of the tail past } q_{p,t} \\
D_t &\leftarrow D_t + (y, w) && \text{(when } w > 0 \text{ and } y \text{ is present)} \\
W_t &\leftarrow W_t + w, \qquad S_t \leftarrow S_t + w^2
\end{aligned}
```

**Decay.** With `half_life` or `lam`, row `r`'s step has the factor `f_r = 0.5^(Δt / half_life)` (or `lam^Δt`), on rows or on the clock. After the row is read, `W_t ← f_r W_t + w`, `S_t ← f_r² S_t + w²` and `weight_sum ← f_r weight_sum + w`. The row enters the digest at the forward weight `w g`, where `g ← g / f_r` starts at 1. A centroid's share of the digest's weight is then the decayed share of its rows, `w_i f(a_i) / Σ_j w_j f(a_j)`. The merge and every read take only such shares, so the digest is the one built from the decay-weighted rows. A row costs `O(1)` more, not a pass over the centroids (forward decay: Cormode, Shkapenyuk, Srivastava and Xu, ICDE 2009). Where `g` reaches `2^64`, every held weight and `g` are divided by the same power of two, which is exact while the weights are normal doubles and moves no read. The factor comes from a pure-Rust `exp2`, the same bits on every platform, because a weight decides which centroids merge. Under a decay the read's end pieces are flat, and its lines are bounded. A rank in the outer half of an end centroid reads that centroid's mean, not a line to the smallest or largest row ever seen, a row whose weight may be long gone. Between two neighboring centroids the line runs only within the lighter one's half-weight of the boundary between them, and each centroid's mean is read elsewhere. An old row stays a centroid of its own until its weight is about `1e-16` of the total, and a line to it would read mass the rows no longer carry. Neighbors of equal weight read the line as an undecayed digest does. Kish's `n_t` is the decayed sums', about `2.885 h` under a half-life of `h` rows, so a level stays withheld while the decayed rows do not identify it.

Centroids stay ordered by mean, spanning at most `1` unit in `k`-space, with an `8δ`-row incoming buffer. Before the first merge, queries read exact buffered rows. Afterward, reads merge a temporary copy (leaving state independent of read frequency) and interpolate between centroid centers from the observed minimum to maximum. Levels closer to `0` or `1` than `sin²(π/δ)/2` (`4.9e-4` at `δ = 100`) fall inside the outer half of an end centroid where interpolation collapses to a line toward the sample extreme. The constructor refuses such levels upfront and reports the required compression (`π / asin(√(2p))`, e.g., `223` for `0.0001`). Merge bounds `k⁻¹(k(q) + 1)` use series-evaluated `sin`/`cos` of `2π/δ` via sine addition so centroids stay the same to the bit across platforms.

**Tail means from centroids.** Levels `< 0.5` report lower-tail expected shortfall `E[X | X ≤ q]`, while levels `≥ 0.5` (including the median) report upper-tail shortfall `E[X | X ≥ q]`. Accumulate tail mass `m = p W_t` from the lower end (or `m = (1 − p) W_t` from the upper end). Interior centroids enter at full mean, while the boundary centroid enters only for its remaining mass, clamped at `q_p,t` so `E[X | X ≤ q] ≤ q` (`max` for upper tails):

```math
\text{es}_{p,t} = \frac{\sum_{i < j} m_i c_i + (m - M_{j-1})\min(c_j,\; q_{p,t})}{m}
```

Values retain their original sign (losses are not negated) and emit null whenever their quantile is withheld. Across `100,000`-row benchmark streams, centroid tail means stayed within `4.3%` of exact values at `δ = 100` and `1.2%` at `δ = 200`. Integrating the piecewise-linear CDF curve drifted up to `97%` on heavy tails because endpoint segments stretch to single extreme samples.

**Sample-size gating.** Using Kish's effective count `n_t = W_t²/S_t`, the `i`-th order statistic sits at expected rank `i/(n + 1)`. Levels past `1/(n + 1)` or `n/(n + 1)` extrapolate beyond sample extremes and emit null with `withheld_reason = "level_beyond_sample"`:

```math
p (n_t + 1) < 1 \quad \text{or} \quad p (n_t + 1) > n_t
```

Under equal weights, `0.25`/`0.75` open at row `4`, `0.05`/`0.95` at row `20`, and `0.01`/`0.99` at row `100` without any hardcoded row floor.

**State size.** Each target stores up to `δ + 1` centroids and `8δ` buffered rows (`16` bytes each) plus a fixed header. That takes roughly `14.5 KB` per target at `δ = 100` and `29 KB` at `200`, fixed at any stream length. Specs exceeding `max_state_bytes` (`256 KB` default) are refused upfront.

#### Notes

**Rank accuracy against exact ranks and the `tdigest` package.** Benchmarks ran `20` seeds of `100,000` normal, lognormal, Student's `t(3)`, and Pareto(`2.5`) draws at levels `0.01`, `0.05`, `0.5`, `0.95`, and `0.99`. Maximum rank error `|F(q̂) − p|` was `2.0e-3` at `δ = 100` (bounded under `3.8e-3`) and `9.3e-4` at `δ = 200` (under `1.8e-3`), matching Python's `tdigest` package within the same tolerances. Error peaks at the median and tightens in the tails where `k_1` narrows centroids.

**Rank accuracy under a decay, against numpy's exact weighted quantile** (`numpy.quantile(..., weights=, method="inverted_cdf")` over the same rows at their decayed weights). The streams were drifting normal, Student's `t(3)` and volatility-cycling lognormal, 10 seeds each, at half-lives of 500, 2,000 and 10,000 rows, read at levels `0.01` to `0.99` once 6 half-lives long. The rank error beyond the heaviest row's share was at most `7.1e-3` at `δ = 100` and `5.4e-3` at `δ = 200`. It is about the error of a digest of the decayed rows' effective size: an undecayed digest of the same Kish size measured up to `5.9e-3` and `4.5e-3`. The tests hold `1.1e-2` at `δ = 100` on such streams, on rows, on an irregular clock with long gaps, on a `Datetime` clock, and with row weights, and hold each read within the rows that keep all but `1e-6` of the decayed weight. A stream whose level jumps by many standard deviations reads a level between the two regimes off a line across the gap, as an undecayed digest does: a jump of 20 standard deviations measured `1.8e-2` at level `0.75`.

**Every read merges the buffer.** Each per-row query merges a copy of the buffer into the centroids in `O(δ log δ)` per target, making a `δ = 100` digest heavier per row than running moments.

### `ddsketch` — how large are this column's quantiles and tails?

*API:* [`rheon.spec.ddsketch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ddsketch) — *Rust:* [`ddsketch_model.rs`](../../crates/rheon-core/src/ddsketch_model.rs) — *Outputs:* [fields](../OUTPUTS.md#ddsketch)

Streaming quantiles and tail means (value at risk and expected shortfall) per target from a relative-accuracy DDSketch supporting exact hard windows and exponential decay, evaluated strictly from prior rows.

| property | specification |
|---|---|
| **Use when** | You track quantiles and tail means within bounded relative value accuracy (`relative_accuracy`), or need decaying or windowed sketches; use [`tdigest`](#tdigest--where-do-this-columns-quantiles-stand) for signed values near zero. |
| **Inputs & outputs** | `targets`, `quantiles` (refuses `features`) → `q<level>_<t>`, `es<level>_<t>`. |
| **Cost & state** | $O(1)$ bucket insert + bucket scan per read; $O(\text{log-range}/\alpha)$ buckets (+ window ring within `max_state_bytes`). |
| **Decay & window** | Supports rounded `half_life`/`lam` decay or exact `window_rows`/`window_size` (mutually exclusive). |
| **Warm-up & gates** | Default `min_weight=0`; withholds `level_beyond_sample` in thin tails or `level_collapsed` after bucket collapse at cap. |

Use `ddsketch` when you want guaranteed relative accuracy (such as within `1%` of the true quantile across orders of magnitude) for latencies, sizes, or losses. Each target keeps its own sketch per group and can forget via exact hard windows (`window_rows` or `window_size`), rounded exponential decay (`half_life` or `lam`), or retain all history (`half_life=inf`). For zero-centered or signed values where rank error matters more than relative value error, use [`tdigest`](#tdigest--where-do-this-columns-quantiles-stand).

**The accuracy is relative to a value's distance from 0.** So a level whose spread is a small share of it, such as a price or a yield, reads in steps of about 1.57% of the level at the default accuracy. For such a series, use [`tdigest`](#tdigest--where-do-this-columns-quantiles-stand) under a `half_life`, or the window operators `rp.ops.rolling_quantile` (exact, over a window) or `rp.ops.ewm_quantile` (its default `center="first"` measures from the first value).

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ddsketch), and output fields in [OUTPUTS.md](../OUTPUTS.md#ddsketch). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `features` (refused) and `half_life`/`lam` beside a window (refused). Row weights set bucket mass—uniform rescaling changes only `weight_sum`—and zero-weight rows do not advance clocks or enter windows.

#### The update

Given `α = relative_accuracy` and `γ = (1 + α)/(1 − α)`, every positive value `x > 0` maps to bucket `k = ⌈log_γ x⌉` covering `(γ^(k−1), γ^k]`. Its representative `2γ^k/(1 + γ)` stays within relative error `α` of every value in the bucket (Masson, Rim, and Lee 2019, logarithmic mapping matching the `ddsketch` package). Negative values map by magnitude into a separate store, and values within ~`2.2e-308` of `0` enter a dedicated zero counter. For a row of weight `w` and value `y`:

```math
\begin{aligned}
q_{p,t} &= \text{representative of the first bucket in value order whose cumulative weight reaches } p W_t \\
\text{es}_{p,t} &= \frac{\sum_{k < j} c_k r_k + (m - C_{j-1})\, r_j}{m} \\
D_t &\leftarrow D_t + (y, w) && \text{(when } w > 0 \text{ and } y \text{ is present)} \\
W_t &\leftarrow W_t + w, \qquad S_t \leftarrow S_t + w^2
\end{aligned}
```

Levels `< 0.5` integrate the lower tail (`m = p W_t` from the smallest value), while levels `≥ 0.5` (including the median) integrate the upper tail (`m = (1 − p) W_t` from the largest). Truncating the boundary bucket to the exact remaining mass guarantees every quantile stays within relative error `α` of NumPy's `inverted_cdf`, and every tail mean stays within `α` times the tail's mean magnitude. Series-evaluated logarithms and powers keep bucket indices the same to the bit across platforms.

**Exact hard windows.** A ring buffer stores each active row's weight and per-target bucket index. Exiting rows subtract their exact weight and drop emptied buckets. Whenever an exiting weight exceeds `2^20` times the remaining sum, bucket sums rebuild from the ring to prevent cancellation loss. Row windows too short to ever identify a requested level are refused upfront (`N ≥ 19` for `0.05`). Under clock windows, aged-out rows evict before the incoming row is read (`closed` governs rows at exact age `window_size`), and `weight_sum` reports only the active window's weight.

**Rounded exponential decay.** Under finite `half_life` or `lam`, each row multiplies every live bucket, the zero counter, and total weights by the clock-step factor `f` after reading and before adding itself, pruning buckets that underflow to `0`. A bucket created `k` rows earlier matches its exact rational decayed sum within relative error `2ku/(1 − 2ku)` (`u = 2⁻⁵³`, ~`2.2e-12` after `10,000` rows). Because decaying factors cannot be undone on single rows, use a hard window whenever exact row eviction is required. Platform math handles `f`, keeping decayed sketches consistent across platforms to the last bits.

**Sample-size gating.** Uses the same Kish-count rule as `tdigest`: any level with `p (n_t + 1) < 1` or `p (n_t + 1) > n_t` emits null with `withheld_reason = "level_beyond_sample"`.

**State size.** Only non-empty buckets are stored (`20` bytes per bucket, or `24` under a window to store row counts). Bucket count is bounded by the data's log-range divided by `ln γ` (roughly `1,470` per store spanning `1e-5` to `1e5` at default `α`), independent of stream length. Row windows add `window_rows (8 + 4m)` bytes for `m` targets (validated upfront). Bucket maps and clock-window rings are checked live against `max_state_bytes` (warning past half).

**Bounded collapse at `max_state_bytes`.** When live buckets hit the memory cap, the fullest sketch collapses the two smallest-magnitude buckets in its larger store (Masson, Rim, and Lee, Section 2.3), mapping future smaller values into that merged bucket. Total mass and ranks stay exact, so quantiles above the merged bucket preserve relative accuracy `α`, while quantiles or tails touching the merged bucket emit null with `withheld_reason = "level_collapsed"`. Under hard windows, exiting rows subtract from the merged bucket and restore uncollapsed accuracy once all merged rows leave. If a clock-window ring still exceeds the cap after full collapse, the run stops with an error.

#### Notes

**Parity against the `ddsketch` package and exact quantiles.** Benchmarks ran `20` seeds of `100,001` normal, lognormal, Student's `t(3)`, and Pareto(`2.5`) rows at unit and variable weights. Bucket keys and counts matched Python's `ddsketch` package exactly, representatives and quantiles agreed within `2` ulps, and every quantile and tail mean stayed within its theoretical `α` bound.

## Where to go next

Return to [Models](../MODELS.md) for shared spec parameters, notation, and warm-up gates, or check [OUTPUTS.md](../OUTPUTS.md) for every field each model writes.

- [Regression models](regression.md) — ridge, RLS, lasso, Kalman filters, Huber, quantile, expectile, SGD, PA, FTRL, factorization machines, GLMs, Tobit censored regression, and isotonic calibration.
- [Forecasting, kernels, and trees](forecasting-and-trees.md) — Holt-Winters, AR, SARIMA, VAR with Granger tests, dynamic factors, kernel ridge, nearest neighbors, incremental trees, forests, rules, and bagging.
- [Covariance, moments, and dependence](covariance-and-moments.md) — EW covariance, streaming PCA, higher-order moments, wide screening, equicorrelation, block and spot realized covariance, audits, spectra, and nonlinear dependence.
- [Clustering and classification](clustering.md) — online clusters, Gaussian and naive Bayes classifiers, multinomial and ordinal regression, nearest neighbors, incremental trees, forests, bagging, and boosting.
- [Sequential tests and regimes](regimes.md) — changepoints, hidden Markov and Markov-switching regimes, sequential tests, and Hawkes processes.
- [Bandits and anomaly detection](bandits-anomalies.md) — contextual bandits and streaming anomaly detectors.
