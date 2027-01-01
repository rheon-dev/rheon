<!-- kind: reference -->
# Sequential tests and regimes

Five models monitor structural properties of a stream without fitting a regression target: testing a target's sign anytime, detecting correlation breaks, dating changepoints, inferring hidden regimes, and estimating self-exciting event intensities. Shared notation, stream parameters, warm-up gates, and memory caps live in [Models](../MODELS.md).

| model | learns by | state / per-row cost | decay (`half_life`) | hard window (`window_size`) | start here when |
|---|---|---|---|---|---|
| [`seqtest`](#seqtest--a-sequential-test-of-a-sign-by-betting) | test | $O(1)$ per target | refused (exact e-process) | refused | anytime-valid sign test or live two-spec comparison |
| [`corrchange`](#corrchange--has-the-correlation-structure-changed) | test | $O(k^2)$ sums (+ window rings) | only when `scalar=True` | exact row or clock window | formal tests for breaks in pairwise feature correlations |
| [`bocpd`](#bocpd--how-long-has-this-regime-lasted) | filter | $O(R d)$ diag or $O(R d^2)$ full | refused (forgets via `hazard` / `hazard_rows`) | refused | posterior over regime run length and break dating |
| [`hmm`](#hmm--which-regime-are-we-in) | filter | $O(K^2 + K d^2)$ state, $O(K d^2)$ | decays state moments & transitions | refused | recurring latent Gaussian regimes with sticky transitions |
| [`hawkes`](#hawkes--how-much-does-each-event-excite-the-next) | solve | $O(p^2)$ state, $O(p^3)$ per row | decays least-squares contrast | exact event or clock window | bursty self- and cross-exciting event streams |

### `seqtest` — a sequential test of a sign, by betting

*API:* [`rheon.spec.seqtest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.seqtest) — *Rust:* [`seqtest.rs`](../../crates/rheon-core/src/seqtest.rs) — *Outputs:* [fields](../OUTPUTS.md#seqtest)

Anytime-valid sequential sign test by betting, accumulating evidence that remains calibrated whenever you stop and inspect it.

| property | specification |
|---|---|
| **Use when** | You monitor anytime-valid evidence for a column's sign or compare two bank specs (`a`, `b`) live on every row without inflating false positives. |
| **Inputs & outputs** | `targets` (or `a`, `b`; refuses `features`) → `log_e_pos_<t>`, `log_e_neg_<t>`, `n_pos_<t>`, `n_neg_<t>` (or `log_e_a_<t>`, `log_e_b_<t>`, `wins_a_<t>`, `wins_b_<t>`). |
| **Cost & state** | $O(1)$ scalar betting update per target; constant state per target. |
| **Decay & window** | Refuses `half_life`, `lam`, `weight`, and `window_size` (every non-zero row is one exact trial). |
| **Warm-up & gates** | Default `min_weight=0`; log-wealth starts at `0` and crosses `ln(1/alpha)` (3.0 for 5%) once evidence accumulates. |

Use `seqtest` to monitor evidence continuously—for example, whether a column leans positive or whether one model beats another—and act the first time it crosses a threshold. Repeatedly peeking at a p-value inflates false positives, whereas the *e-process* maintained by `seqtest` stays valid at every row. Use [`rp.eval.seqtest`](https://rheon-dev.github.io/rheon/eval.html#rheon.polars.eval.seqtest) for the same test on an in-memory frame, and [`rp.eval.compare_specs`](https://rheon-dev.github.io/rheon/eval.html#rheon.polars.eval.compare_specs) to compare several specs in one table.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.seqtest), and output fields in [OUTPUTS.md](../OUTPUTS.md#seqtest). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `weight`, `half_life`, and `lam` (all refused). Every non-zero row counts as one trial. Set a target to null to skip a row.

#### The update

Each target tracks the log-wealth of two gamblers betting on positive and negative signs respectively, staking the Krichevsky-Trofimov fraction implied by prior counts (and staking `0` whenever prior counts do not favor that side). Zero or null targets place no bet and increment no count:

```math
\begin{aligned}
s &= \mathop{\mathrm{sign}}\nolimits(y) && (n^+, n^- \text{ counted before this row},\; n = n^+ + n^-) \\
b^+ &= \max\!\left(0,\; \frac{n^+ - n^-}{n + 1}\right), & b^- &= \max\!\left(0,\; \frac{n^- - n^+}{n + 1}\right) && \text{(stakes)} \\
\ln E^+ &\leftarrow \ln E^+ + \ln(1 + b^+ s), & \ln E^- &\leftarrow \ln E^- + \ln(1 - b^- s)
\end{aligned}
```

#### Example

**Cross the 5% threshold when a sign bias exists, and stay below when none exists.** Simulate a `54%`-positive column alongside a symmetric `50/50` column and print the first row where log-evidence reaches `ln 20`:

```python
import math

import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate one column with a small positive drift (54% positive) and one symmetric null column.
rng = np.random.default_rng(9)
n = 3000
pl.DataFrame({
    "edge": rng.normal(0.1, 1.0, n),                           # positive ~54% of rows
    "none": rng.normal(0.0, 1.0, n),                           # symmetric around zero
}).write_parquet("signs.parquet")

# Run seqtest and locate the first row where each column crosses log(20) (alpha = 0.05).
sign = rp.spec.seqtest("sign", targets=["edge", "none"])
out = pl.scan_parquet("signs.parquet").rheon.fit_predict([sign]).collect().unnest("sign")
for col in ("edge", "none"):
    passed = out.with_row_index("row").filter(pl.col(f"log_e_pos_{col}") >= math.log(20))
    when = f"at row {passed['row'][0]}" if passed.height else "never"
    print(f"{col}: the evidence first passes the 5% level {when}")
```

```text
edge: the evidence first passes the 5% level at row 324
none: the evidence first passes the 5% level never
```

#### See also

Guides and related tools:

- Interpret log-wealth thresholds in [Read a sequential test](../how-to/read-a-sequential-test.md).
- Compare two bank specs row by row with `a` and `b` in [Compare two models](../how-to/compare-two-models.md#read-the-comparison-on-every-row).
- [`rp.eval.seqtest`](https://rheon-dev.github.io/rheon/eval.html#rheon.polars.eval.seqtest): Polars expression over an in-memory frame that matches to the bit.
- [`rp.eval.compare_specs`](https://rheon-dev.github.io/rheon/eval.html#rheon.polars.eval.compare_specs): multi-spec evaluation table.

#### Notes

**Closed-form parity.** Whenever `max(0, …)` never binds on a side, wealth equals the Beta(½, ½) mixture `2ⁿ B(n⁺+½, n⁻+½) / π`. The test suite verifies this closed form alongside parity to the bit with `rp.eval.seqtest`.

### `corrchange` — has the correlation structure changed?

*API:* [`rheon.spec.corrchange`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.corrchange) — *Rust:* [`corrchange.rs`](../../crates/rheon-core/src/corrchange.rs) — *Outputs:* [fields](../OUTPUTS.md#corrchange)

Structural-break tests for changes in pairwise feature correlations across three test designs (`"monitor"`, `"sequential"`, `"window"`).

| property | specification |
|---|---|
| **Use when** | You run formal hypothesis tests (`"monitor"`, `"sequential"`, `"window"`) for structural breaks in pairwise feature correlations; use [`deco`](covariance-and-moments.md#deco--one-correlation-for-the-whole-matrix) to track smooth average correlation. |
| **Inputs & outputs** | `features` (no `targets`), `kind` → `stat`, `crit`, `flag`, `since_flag`, `since_change`, optional `n_flagged`. |
| **Cost & state** | $O(k^2)$ per row (`"monitor"`/`"sequential"`) or $O(k^3)$ block merge + periodic permutations (`"window"`); $O(k^2 + W k)$ state. |
| **Decay & window** | `half_life` accepted only when `scalar=True`; supports exact `window_rows` and `window_size` (+ `monitor_span`). |
| **Warm-up & gates** | Default `min_weight=0`; `"monitor"` withholds `scale_ratio_moved` when variance ratios shift rather than correlation. |

Use `corrchange` to test whether correlations among feature columns shifted, selecting the test regime with `kind`. Use [`bocpd`](#bocpd--how-long-has-this-regime-lasted) to estimate regime run length for levels and spreads, and [`deco`](covariance-and-moments.md#deco--one-correlation-for-the-whole-matrix) to track a smoothly varying average equicorrelation.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.corrchange), and output fields in [OUTPUTS.md](../OUTPUTS.md#corrchange). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `half_life` and `lam` (accepted only when `scalar=True`).

#### The update

Each `kind` answers a distinct structural-break question:

| `kind` | the question | reports | against | a change is found |
|---|---|---|---|---|
| `"monitor"` | was the correlation constant over a span? | on a span's last row | the span's own correlation | at the span's end, up to `window_rows` rows late, and reliably only where it falls well inside a span |
| `"sequential"` | has it left the level a stable history set? | on each row tested against the history, from the fourth on | a history of `window_rows` rows | as soon as it crosses a boundary |
| `"window"` | how big is the change? | on every row once both windows are full, `2·window_rows` rows in | the window before | as soon as the two windows differ |

Under `"monitor"` and `"sequential"`, the test statistic is the maximum over all feature pairs, adjusting `alpha` (`0.05` default) via `"bonferroni"` (`alpha / npairs`), `"holm"` (Holm-Bonferroni step-down), or `"none"`. Set `emit_n_flagged=True` to emit `n_flagged`, the count of pairs flagged at the adjusted level.

`kind="monitor"` implements the linearized closed-sample constancy test of Wied, Krämer, and Dehling (2012) over spans of `T = window_rows` rows. Standardizing each span to `x̃`, `ỹ` with correlation `ρ̂` and Bartlett long-run standard deviation `D̂` of `ξ`, each span's final row reports per pair:

```math
\begin{aligned}
\xi_t &= \tilde{x}_t \tilde{y}_t - \frac{\hat{\rho}}{2}(\tilde{x}_t^2 + \tilde{y}_t^2) \\
Q &= \frac{\max_{1 \le j \le T} \bigl\lvert \sum_{t \le j} \xi_t \bigr\rvert}{\sqrt{T}\,\hat{D}} \\
\text{crit} &= (1 - \alpha) \text{ quantile of } Q\text{'s finite-sample law at } T \text{ rows and bandwidth } L
\end{aligned}
```

`crit` reads a pre-simulated Gaussian finite-sample table (correlation-invariant): the asymptotic Kolmogorov quantile minus `0.5826/√T` failed at `T ≤ 200` (flagging `20%` of stable spans when bandwidth reached half the span). Linearized partial sums of `ξ` share the same limit without the paper's raw `max_j (j/√T)·|ρ̂_j − ρ̂_T| / D̂`. That raw form fluctuates near `±1` at two rows and flagged `26%` of stable `100`-row spans at `ρ = 0.9`. A pair flags only if the matching CUSUM of `x̃² − ỹ²` (scale-ratio stability) stays below `crit`. Otherwise the flag is withheld as `scale_ratio_moved`.

`kind="sequential"` implements Wied and Galeano (2013). Each cycle treats `window_rows` rows as stable history, estimating $\hat{\rho}_h$, its lag-0 influence variance, and its Bartlett autocorrelation ratio. It then monitors up to `monitor_rows` subsequent rows before beginning a new history on a flag or cycle completion.

On monitored row $`k \ge 4`$, Fisher-transformed deviations use exact finite-sample information ($`I_h = m - 3`$, $`I_k = k - 3`$) and finite-sample debiased pooled lag-0 variance scaled by the history's Bartlett autocorrelation ratio. Both $`\hat{\rho}_k`$ and $`\hat{\rho}_h`$ clamp symmetrically to the monitored row's resolution cap $`\pm(1 - 1 / (2k))`$ before $`\mathop{\mathrm{atanh}}\nolimits`$, eliminating near-collinear false alarms from one-sided clamping while still flagging genuine drops. The statistic scales by the exact Student-$`t`$ supremum inflation $`\mathop{\mathrm{infl}}\nolimits(\nu_{\text{pool}}(k), \alpha_{\text{pair}})`$, solved by inverting the alternating tail series $`4\sum_{j \ge 0} (-1)^j P\bigl(T_{\nu_{\text{pool}}} > (2j + 1)c\bigr) = \alpha_{\text{pair}}`$ at the pooled Satterthwaite degrees of freedom $`\nu_{\text{pool}}(k)`$:

```math
\begin{aligned}
V_k &= \frac{I_k}{\sqrt{I_h}} \cdot \frac{\lvert \mathop{\mathrm{atanh}}\nolimits \hat{\rho}_k - \mathop{\mathrm{atanh}}\nolimits \hat{\rho}_h \rvert}{\hat{s}_{\text{pool}}(k)}, \qquad m = \text{window\_rows} \\
\text{stat} &= \max_{\text{pairs}} \frac{V_k}{w(I_k / I_h) \cdot \mathop{\mathrm{infl}}\nolimits\!\bigl(\nu_{\text{pool}}(k), \alpha_{\text{pair}}\bigr)} \\
w(b) &= (1 + b)\left(\frac{b}{1 + b}\right)^\gamma, \qquad \gamma = \text{boundary\_gamma},\quad 0 \le \gamma \le 0.49
\end{aligned}
```

Rows flag when `stat` exceeds `crit`. Centered fourth co-moments update in $O(1)$ per row. Whenever monitored rows approach collinearity ($1 - \hat{\rho}_k^2 \le 10^{-5}$), the detector falls back in constant time to the history's debiased scale (using a two-pass rescaled pass only on non-finite overflow) so genuine moves into collinearity still flag. Whereas the paper's raw detector $(k/\sqrt{m})\cdot\lvert\hat{\rho}_k - \hat{\rho}_h\rvert / \hat{D}$ flagged `25%`–`33%` of null cycles immediately at $\gamma = 0.45$, this Fisher-scaled, pooled-variance form holds empirical family-wise size near or below nominal $\alpha$ across short histories, heavy tails, and wide feature sets.

Every `kind` accepts clock spans via `window_size` (and `monitor_span`) in place of row counts, testing each span at its actual row count and rescaling the window critical value to the current two window sizes.

`kind="window"` computes `‖vech(R_pre − R_post)‖₁` (or max absolute entry under `norm="linf"`) across two adjacent windows of `window_rows` rows, where `vech` stacks upper-triangle correlations of `R_pre` and `R_post`. It flags against either a permutation quantile or an explicit `crit`.

See *The long-run deviation*, *The monitor test*, *The sequential test*, and *The window test* in the docstring's Notes for critical values, `D̂`, and break dating.

#### Example

**Detect a correlation break soon after it starts.** Two series stay uncorrelated until row `2,200`, then jump to correlation `0.7`. `kind="sequential"` flags the break at row `2,295` (`95` rows after the step) with zero false alarms before row `2,200`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate two series switching from correlation 0.0 to 0.7 at row 2,200.
rng = np.random.default_rng(10)
n = 4000
rho = np.where(np.arange(n) < 2200, 0.0, 0.7)                 # correlation step at row 2,200
a, e = rng.standard_normal((2, n))
pl.DataFrame({"a": a, "b": rho * a + np.sqrt(1 - rho**2) * e}).write_parquet("break.parquet")

# Monitor sequentially (500 history rows + up to 1,000 monitored rows per cycle).
watch = rp.spec.corrchange(
    "watch", features=["a", "b"],
    kind="sequential",           # test each incoming row against stable history
    window_rows=500,             # 500-row baseline history
    monitor_rows=1000,           # up to 1,000 monitored rows per 1,500-row cycle
)
out = pl.scan_parquet("break.parquet").rheon.fit_predict([watch]).collect().unnest("watch")
for r in out.with_row_index("row").filter(pl.col("flag")).iter_rows(named=True):
    print(f"flag at row {r['row']}: stat {r['stat']:.2f} past crit {r['crit']:.2f}")
```

```text
flag at row 2295: stat 1.83 past crit 1.83
```

The break occurs inside the second cycle's monitoring phase (starting at row `2,000`) and triggers at row `2,295`, with zero flags in the first cycle or before the break.

#### See also

Guides and related models:

- Tune `boundary_gamma` (`γ` in `w(b)`) and group consecutive window flags in [Detect a break](../how-to/detect-a-break.md#watch-the-features-correlations-with-corrchange).
- [`bocpd`](#bocpd--how-long-has-this-regime-lasted): posterior over regime run length.
- [`deco`](covariance-and-moments.md#deco--one-correlation-for-the-whole-matrix): continuously tracked matrix equicorrelation.
- [REGIMES.md](../REGIMES.md): size and power benchmarks against the original papers.

#### Notes

**Exact diffusion critical values for `"sequential"`.** Rather than simulating quantile `q` for `γ > 0`, `corrchange` solves an absorbing-boundary diffusion PDE ([`boundary.rs`](../../crates/rheon-core/src/boundary.rs)). Because solver time scales as `1/(1/2 − γ)` (seconds at `0.49`, hours near `1/2`), `boundary_gamma > 0.49` is refused.

**O(1)-in-window block merging and permutation cadence.** `kind="window"` merges exact block summaries (count, offset mean, and centered co-moments) via pairwise steps, reading only ~`p/2 + 3` boundary rows for `p` features with zero exit-subtraction drift. Storing each block's mean relative to an internal anchor preserves full precision even at level `1e8` with unit spread. Permutation redraws shuffle `2 * window_rows` pooled rows `n_perm` times every `permute_every_rows` reports (default `window_rows`), amortizing work to `n_perm * p**2` per row. Each quantile serves up to `permute_every_rows − 1` subsequent reports.

**Size and power benchmarks.** `"monitor"` stays at or below nominal `5%` size across spans and correlations ([Is the monitor the size its paper says?](../REGIMES.md#2-is-the-monitor-the-size-its-paper-says), [And is it the power its paper says?](../REGIMES.md#3-and-is-it-the-power-its-paper-says)). `"sequential"` holds `0.05`–`0.07` size across `boundary_gamma` on Wied and Galeano's design (where their Table 2 reached `0.174` at `0.45`) with critical values within `0.03` of Table 1 ([The sequential detector against its paper](../REGIMES.md#9-the-sequential-detector-against-its-paper)). `"window"` flags at rate `alpha` per report, with a full window-length stretch containing a flag roughly one-third of the time (see *The window test* in the docstring's Notes).

### `bocpd` — how long has this regime lasted?

*API:* [`rheon.spec.bocpd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bocpd) — *Rust:* [`bocpd.rs`](../../crates/rheon-core/src/bocpd.rs) — *Outputs:* [fields](../OUTPUTS.md#bocpd)

Bayesian online changepoint detection maintaining a full posterior distribution over current regime run length.

| property | specification |
|---|---|
| **Use when** | You track the full posterior over current regime age (`run_mode`) and date abrupt level or spread breaks without fixing a finite set of states; use [`hmm`](#hmm--which-regime-are-we-in) for recurring regimes. |
| **Inputs & outputs** | `features` (no `targets`) → `p_change`, `run_mode`, `run_mean`, `pred_<f>`, `loglik`. |
| **Cost & state** | $O(R d)$ (`"diag"`) or $O(R d^3)$ (`"full"`) across $R$ live runs; $R$ bounded by `prune_below` with `max_break_date_error`, by `max_run`, and by `max_state_bytes`. |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size` (forgetting is governed by `hazard_rows`, clock `hazard`, or `neg_binomial`). |
| **Warm-up & gates** | Default `min_weight=1`; omits priors → withholds `below_warm_rows` until Kish count hits 9 (or 2 with known `obs_var`). |

Use `bocpd` (Adams and MacKay 2007) to estimate how many rows have elapsed since the last structural break—answering "we are 40 rows into a new regime" rather than just firing a binary alert. Use [`corrchange`](#corrchange--has-the-correlation-structure-changed) for formal correlation-break tests, and a regression model's `emit_breaks` for breaks in linear coefficients.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bocpd), and output fields in [OUTPUTS.md](../OUTPUTS.md#bocpd). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `half_life` and `lam` (refused because the run-length posterior handles forgetting, controlled by expected run length `hazard_rows` or clock-time `hazard`).

#### The update

With constant per-row break hazard `H = 1/hazard_rows` and posterior predictive density `π_r` for run length `r`, `bocpd` runs Adams and MacKay's Algorithm 1:

```math
\begin{aligned}
\text{growth:}\quad & P(r_t = r + 1,\; x_{1:t}) = P(r_{t-1} = r,\; x_{1:t-1})\, \pi_r\, (1 - H) \\
\text{changepoint:}\quad & P(r_t = 0,\; x_{1:t}) = \sum_r P(r_{t-1} = r,\; x_{1:t-1})\, \pi_r\, H
\end{aligned}
```

With clock-based `hazard` (`τ` in clock units, rows without a clock, or a duration like `"1h"` on temporal clocks), elapsed gap `d` introduces pre-row break probability `h = 1 − exp(−d/τ)`. Before reading the row, fraction `h` of every run's mass shifts to run length `0`, and Algorithm 1 then steps with `H = 0`. Thus `hazard_rows` assumes breaks occur per observation regardless of gap size, whereas `hazard` models breaks in continuous clock time. Under `hazard`, long gaps make breaks near certain and duplicate timestamps cannot start a run. On unit-spaced steps, the two match at `hazard_rows = 1/(1 − e^{−1/τ})` on every field except `p_change`, related by `p_rows = H + (1 − H)·p_clock`.

Setting `hazard_kind="neg_binomial"` models run length as negative binomial on `{k, k + 1, ...}` with shape `hazard_k >= 1` and per-row probability `hazard_p` in `(0, 1]`. Its hazard `H(r) = P(L = r + 1) / P(L >= r + 1)` equals `0` while `r + 1 < hazard_k` and approaches `hazard_p` as a regime ages. This reduces early false alarms, with `hazard_k = 1` recovering constant hazard `1 / hazard_p`.

**Birth-level prior (`prior_level`, `mean_precision_prior`).** When `mean_prior` is omitted, `prior_level` defaults to `"birth"`. Each newborn run ($r = 0$) centers on the stream's posterior predictive mean at birth, $\mathcal{N}(\text{level}_{\text{now}}, \sigma^2 / \kappa_0)$, so a traveling level never blinds future breaks. Supplying `mean_prior` implies `prior_level="fixed"`, which shares one global prior mean across every run (Adams and MacKay 2007). Passing `prior_level="birth"` beside `mean_prior` is refused. `mean_precision_prior` ($\kappa_0$) defaults to `0.01` rows of prior weight, letting newborn runs accept larger level shifts while tightening around the prior mean as $\kappa_0$ grows.

**Known variance (`obs_var`) and warm-up.** Supplying `obs_var` (scalar or per-feature known variance) selects a per-feature normal-normal conjugate model using `mean_prior` and `covariance_prior` as the unknown mean's prior. When priors are omitted, `warm_rows` defaults to `2` regardless of dimension `d`. Without `obs_var`, unknown-covariance warm-up defaults to Kish count `9` (variance relative standard error `1/2`), plus more than `d + 1` rows under `covariance_type="full"` for positive definiteness. Each feature needs that count from the values that are not left out as far from the rest, for which at most twice the rows are held. Mean-only warm-up defaults to `d + 2` rows.

**The prior from the first rows (`warm_outlier_threshold`).** Each feature's prior mean and variance are those of its held values, without the ones more than `warm_outlier_threshold` standard deviations from the rest ([Notes](#notes-2)). Under `covariance_type="full"` the prior covariance also has the correlations of the rows with no value left out, and counts as `m` rows:

```math
\Psi_0 = m\, S,\qquad \nu_0 = d + 1 + m,\qquad S_{ii} = v_i,\qquad S_{ij} = (1 - a)\, R_{ij} \sqrt{v_i v_j}
```

`v` are the variances, `R` the correlations, and `a` in $[0, 1]$ Ledoit and Wolf's shrinkage for a diagonal target, which is larger the less the rows say about the correlations. A few rows give correlations far from the true ones, and a prior that believes them predicts badly in some direction. `m` is `(d + 1)/2` by default: a covariance has $d(d + 1)/2$ free values and a row brings $d$. Set it with `degrees_of_freedom_prior`, which is `d + 1 + m`. `S` is the prior covariance's mean at any `m`. A `covariance_prior` given without `degrees_of_freedom_prior` takes the place of `S`. Given with it, `covariance_prior` is $\Psi_0$.

**Memory cap (`max_state_bytes`).** Active runs are bounded by `max_state_bytes` (default `256 KiB`, at most `max_total_bytes`) per group, sizing a run at `8 (3 + 4d)` bytes under `"diag"` and `8 (3 + 3d + d²)` under `"full"`, each `8d` less with `prior_level="fixed"`. Whenever pruning and folding leave more runs than the cap allows, runs are dropped until they fit, preserving run `0` and the heaviest of the others. The cap comes before `max_break_date_error`: first go the runs whose neighbors are within the tolerance, lightest first, and then those that leave the smallest gap for their age, so a cap too small for the tolerance makes break dates coarser. Under `"full"` the default cap is too small for the default tolerance from about 34 features. That tolerance asks for 22 to 28 runs, and `256 KiB` holds 29 at 32 features, 19 at 40, 13 at 48 and 7 at 64. Set `max_state_bytes` higher there, such as `8 << 20`. `summary()` counts in `n_capped` the rows on which the cap dropped a run that the tolerance would have kept. Under `max_break_date_error=float("inf")` the lowest-mass runs go.

#### Example

**Date a volatility regime shift via `run_mode`.** Spread quadruples at row `1,000`. `run_mode` detects the break at row `1,009` and pins its origin to row `1,001` as evidence accumulates:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a series whose standard deviation jumps from 1.0 to 4.0 at row 1,000.
rng = np.random.default_rng(11)
n = 2000
scale = np.where(np.arange(n) < 1000, 1.0, 4.0)               # 4x spread jump at row 1,000
pl.DataFrame({"x": rng.standard_normal(n) * scale}).write_parquet("spread.parquet")

# Fit BOCPD and compute the inferred regime start index (row - run_mode).
runs = rp.spec.bocpd("runs", features=["x"], hazard_rows=500.0)    # expected run length 500 rows
out = pl.scan_parquet("spread.parquet").rheon.fit_predict([runs]).collect().unnest("runs")
out = out.with_row_index("row").with_columns(began=pl.col("row") - pl.col("run_mode"))   # inferred regime start
# Compare inferred break date against peak p_change right after the break.
found = out.filter((pl.col("row") >= 1000) & (pl.col("began") >= 1000)).row(0, named=True)
print(f"first row whose run began after the break: {found['row']}, dated to row {found['began']}")
for row in (1050, 1999):
    print(f"row {row}: the regime began at row {out['began'][row]}")
print(f"largest p_change on rows 1000 to 1049: {out['p_change'][1000:1050].max():.2f}")
```

```text
first row whose run began after the break: 1009, dated to row 1008
row 1050: the regime began at row 1001
row 1999: the regime began at row 1001
largest p_change on rows 1000 to 1049: 0.95
```

By row `1,009`, the posterior shifts onto the new regime, and by row `1,050` it dates the origin to row `1,001` (within one row of truth) and holds it through row `1,999`. Read regime age from `run_mode` alongside `p_change`.

#### See also

Guides and related models:

- Tune `hazard`, priors, and `robust_beta` in [Choose a changepoint hazard](../how-to/choose-a-changepoint-hazard.md).
- Read `run_mode` versus `p_change` in [Detect a break](../how-to/detect-a-break.md#date-a-regime-with-bocpd).
- [`corrchange`](#corrchange--has-the-correlation-structure-changed): formal tests for correlation breaks.
- [`hmm`](#hmm--which-regime-are-we-in): fixed set of recurring latent regimes.
- [Two changepoint detectors on the same break](../REGIMES.md#5-two-changepoint-detectors-on-the-same-break): side-by-side comparison of `bocpd` and `corrchange`.

#### Notes

**Reference parity.** With `max_break_date_error=0` no run is dropped for its probability, and the posterior is the one `bayesian_changepoint_detection` computes. At the defaults each run kept holds the probability of every break it stands for, so `p_change` and `run_mode` match the package's within the probability that was moved between runs.

**Breaks are not missed for being dropped early (`max_break_date_error`).** `bocpd` keeps one run for each row the current regime may have begun on. A new run predicts its first rows from the prior, which is wide, so after a break it starts well behind the run in progress and catches up only as rows of the new regime arrive. Each feature puts it further behind. If every run under `prune_below` were dropped, the run that fits the new regime would be gone before it could catch up, and no later run is as old as the break.

`max_break_date_error` is the most a break's date may be off by, as a share of how long ago the break was. A run under `prune_below` is dropped only where the runs kept on either side of it are within that share of its age. At the default `0.5`, a break 100 rows ago has a run that began on it or fewer than 50 rows after it. The runs kept thin out with age, so their number grows with the logarithm of the regime's length. A smaller value is more exact and holds more runs, `0` holds them all, and `inf` has no limit: runs are then dropped by `prune_below` alone, as in 2.4.0 and earlier.

This table counts the breaks found on 8 streams of normal data, each with a break at row `1,200`, under `covariance_type="diag"`. A break counts as found when `run_mode` dates it to within 20 rows, inside 400 rows. In brackets is the median number of rows after the break at which that first happens:

| features | every spread halves: `inf`, `0.5` | one level moves by 2 standard deviations: `inf`, `0.5` | every spread doubles: `inf`, `0.5` |
|---:|---:|---:|---:|
| 4 | 8 (14), 8 (14) | 8 (12), 8 (12) | 8 (11), 8 (11) |
| 5 | 2 (17), 8 (14) | 8 (15), 8 (15) | 8 (6), 8 (6) |
| 6 | 1 (18), 8 (16) | 7 (17), 8 (16) | 8 (5), 8 (5) |
| 8 | 0, 8 (16) | 1 (20), 8 (27) | 8 (3), 8 (3) |
| 10 | 0, 8 (15) | 1 (7), 8 (27) | 8 (5), 8 (5) |
| 20 | 0, 8 (14) | 0, 8 (71) | 8 (2), 8 (2) |

At `0`, which keeps every run of any mass, the median delays are the same to one row. So the default gives up little here: most breaks are found while they are recent, when half their age is a few rows.

A value far outside the data has the same effect at any number of features. The run that takes it in becomes very wide and leads from then on, and each new run is centered on that run's mean, far from the data. After a value `1e9` standard deviations out, a shift of 3 standard deviations 1,500 rows later was missed under `inf` on 4 streams of 4 at 1, 3 and 4 features. At the default it was found on all 4 within 4 rows.

A change of scale has the same effect with no value far out, at one to four features too. The first rows set the prior's spread for good, so in a regime whose spread is far from theirs each new run starts further behind. This table counts the breaks missed on 8 streams, where the spread becomes 10 or 0.1 times that of the first 300 rows and a break follows 900 rows later. A break counts as missed when no run begun on it or after it, or up to 5 rows before, leads within 400 rows:

| features | 10 times, one level moves by 1 standard deviation: `inf`, `0.5` | 10 times, every spread halves: `inf`, `0.5` | 0.1 times, one level moves by 1 standard deviation: `inf`, `0.5` | 0.1 times, every spread halves: `inf`, `0.5` |
|---:|---:|---:|---:|---:|
| 1 | 0, 0 | 0, 0 | 3, 0 | 8, 4 |
| 2 | 3, 0 | 0, 0 | 7, 0 | 8, 3 |
| 3 | 7, 1 | 1, 0 | 8, 5 | 8, 4 |
| 4 | 4, 0 | 1, 0 | 8, 8 | 8, 5 |

The breaks still missed at 0.1 times are the prior's: it is ten times too wide for the rows, and a new run needs more than 400 of them to make up for it. Where a stream's scale moves that far, divide each feature by a trailing standard deviation first.

Four limits remain. The share is of what dropping runs adds to a date, and what the rows themselves leave uncertain comes on top. `max_state_bytes` comes first, so a cap too small for the runs asked for can move a date by more. No break is dated further back than `max_run - 1` rows. And the share counts learned rows, not their weight and not clock time. [`summary()`](../how-to/inspect-a-bank.md) counts in `n_recovered` how often the likeliest run became one that `prune_below` alone would have dropped. To see what a setting costs in dates on your data, run a sample beside `max_break_date_error=0` and compare `run_mode`. The sum of `loglik` says which of two settings predicts better, and nothing about their dates.

**A value far out in the first rows can move `run_mode` with no break, at many features.** The run that begins just after the value fits best in the end. It is light for its first rows and may be dropped, and then a younger run stands for it. That run may pull ahead of the run from the first row, so `run_mode` moves to a later start, within the share of its age. This table counts the streams of 40 on which the start moved by over 20 rows, in 440 rows with no break after one value far out in the third row:

| features, the value in standard deviations | `0.5` | `0.2` | `0.5` with `prune_below=1e-15` | `0` | `inf` |
|---|---:|---:|---:|---:|---:|
| 8, 10 | 0 | 0 | 0 | 0 | 0 |
| 20, 12 | 2 | 0 | 0 | 0 | 0 |
| 20, 15 | 20 | 0 | 0 | 0 | 0 |
| 20, 20 | 1 | 0 | 0 | 0 | 0 |

The start is the far value's own, and the default dates it late. At `0` the likeliest run becomes the one that begins on the row after the value, on all 40 streams of the third line, since that run never learned the value. At `0.5` the start moves to row 16 or 32 on most of them. `0.2` brings it to rows 4 to 16, at about twice the cost of a row. `prune_below=1e-15` brings it to row 17 at the latest, and costs nothing more at 20 features. At five features or fewer a row takes 3 to 40 times as long as at `1e-9`, so set it only with many features. `inf` does not move the start because it mostly keeps the far value inside the regime, and its predictions are the worst of the five: at 20 features and 15 standard deviations `loglik` is 0.04 a row below the default's.

A row takes 2 to 6.5 times as long at the default as at `inf` under `"diag"` and 2.4 to 10 times under `"full"`, and the state is 2 to 7 times the size. Under `"full"` the column for `inf` is not 2.4.0's cost, since the prior changed too: 2.4.0 took 1.6, 1.5 and 2.3 µs at 3, 8 and 20 features. At one feature it depends on the stream: on six quiet streams of 6,000 rows a row took 1.1 to 2.0 times as long, 31 to 84 µs. What it costs is below, in microseconds a row and bytes of state a group, on normal data with no break. It was measured on an Apple M4 Pro with one thread at a load average of 12, the best of five runs of 20,000 rows. One feature took three runs of 6,000 rows, and `"full"` runs of 2,400 to 8,000.

| features | `covariance_type` | `inf` | `0.5` | `0.2` |
|---:|---|---:|---:|---:|
| 1 | `"diag"` | 15 µs, 17 KB | 31 µs, 39 KB | 31 µs, 39 KB |
| 3 | `"diag"` | 0.59 µs, 1.1 KB | 2.2 µs, 3.9 KB | 4.5 µs, 7.7 KB |
| 8 | `"diag"` | 0.46 µs, 1.6 KB | 2.5 µs, 8.7 KB | 5.2 µs, 18 KB |
| 20 | `"diag"` | 0.62 µs, 3.5 KB | 4.0 µs, 20 KB | 8.4 µs, 42 KB |
| 3 | `"full"` | 2.1 µs, 2.9 KB | 4.9 µs, 6.2 KB | |
| 8 | `"full"` | 0.87 µs, 3.1 KB | 7.7 µs, 20 KB | |
| 20 | `"full"` | 2.3 µs, 13 KB | 23 µs, 91 KB | |

`0` holds every run up to `max_run` and `max_state_bytes`, which at 8 features allows about 900 runs under `"diag"`, so it is for checking a sample, not for long streams.

A bank saved by 2.4.0 or earlier goes on without the limit, as it was fitted. A saved bank's settings do not change, so to take the limit, fit a new bank on recent rows.

**A wild value in the first rows does not hide later breaks (`warm_outlier_threshold`).** The prior's spread decides, for the life of the stream, what counts as a break. Set by nine rows of which one is a thousand times too large, it makes every later change look small. So a value more than `warm_outlier_threshold` standard deviations from the rest of its feature is left out of the prior. The row itself is still learned. The limit is widened for how few rows there are to judge by: at nine rows, `4` leaves out half of the values 8.5 standard deviations away, and nearly all of those 15 away.

This table counts the breaks found on 12 streams of normal data with one level shift of 3 standard deviations at row 200, after a value 1,000 standard deviations out in the third row. In brackets is the median number of rows after the break at which `run_mode` first dates it to within 20 rows:

| features | `covariance_type` | `inf` | `4` | with no wild value |
|---:|---|---:|---:|---:|
| 1 | `"diag"` | 0 | 12 (3) | 12 (3) |
| 3 | `"diag"` | 0 | 12 (3) | 12 (3) |
| 8 | `"diag"` | 0 | 12 (11) | 12 (10) |
| 3 | `"full"` | 0 | 12 (3) | 12 (3) |
| 8 | `"full"` | 0 | 12 (30) | 12 (8) |

Where no value is left out, nothing changes. On normal data a value is left out by chance in 1 start of 1,600 for each feature. On heavy-tailed data it is 2.5 starts of 100 for Student's t with 3 degrees of freedom and 13 of 100 for lognormal values, which makes the prior a little narrower. A column with one value in most of its rows, such as a count, an indicator or a spread in ticks, has nothing left out, so a wild value at its start still widens the prior. Give such a column a `covariance_prior`. With a long `warm_rows` and one value in close to half of the first rows, the threshold can leave out ordinary values and report breaks that are not there, on 9 streams of 40 against 3 at 30 rows and 45%: give `warm_outlier_threshold=float("inf")` there.

While the prior waits for its rows, a group holds `8 (d + 4)` bytes a row, and at most twice the rows it would hold without the setting. At equal weights and 3, 10 and 30 features that is up to 1.0, 2.0 and 4.9 KB under `"diag"`, and 1.0, 2.7 and 17 KB under `"full"`.

**How much the full covariance's prior weighs (`degrees_of_freedom_prior`).** A new run predicts from the prior until it has more rows than the prior counts as. Counted as one row whatever the number of features, the prior predicts a new run's first rows very loosely, so the run in progress stays ahead long after a break. Two things changed after 2.4.0: the prior counts as `(d + 1)/2` rows by default, and the correlations read from the first rows are shrunk toward 0. This table tells their parts apart, on 12 streams of normal data whose features have correlation 0.6, with a break at row 400, in the form of the table above. **A** is a count of 1 with the correlations as they are, **B** a count of 1 with them shrunk (`degrees_of_freedom_prior=d + 2`), and **C** the default:

| features | every spread halves: A, B, C | one level moves by 2 standard deviations: A, B, C | the correlation goes: A, B, C |
|---:|---:|---:|---:|
| 3 | 12 (20), 12 (19), 12 (21) | 12 (4), 12 (4), 12 (4) | 12 (39), 12 (34), 12 (32) |
| 5 | 12 (29), 12 (19), 12 (22) | 12 (9), 12 (5), 12 (5) | 12 (53), 12 (37), 12 (16) |
| 8 | 12 (42), 12 (20), 12 (23) | 12 (46), 12 (10), 12 (9) | 11 (83), 12 (41), 12 (31) |
| 16 | 12 (85), 12 (43), 12 (27) | 0, 1 (398), 12 (67) | 7 (7), 11 (5), 12 (68) |
| 24 | 11 (141), 9 (72), 12 (29) | 0, 0, 1 (359) | 3 (12), 11 (7), 12 (161) |

Up to 8 features the shrinkage brings most of the gain in finding a level or a spread, and from 16 features the count does. At 16 and 24 features a quick find of a lost correlation under A or B mostly does not last. At 24 features B ends with a start 127 to 161 rows before the break on all 12 streams. Past about 50 features the default count is too small, and the likeliest run starts over on rows with no break. Set `degrees_of_freedom_prior` nearer `2 (d + 1)` there. On heavy-tailed data `"full"` starts runs where there is no break at any count, so use `"diag"` with `robust_beta` there.

**The heavier count costs breaks where the stream is much quieter than its first rows.** The first rows set the prior's spread for good, and a prior of more rows takes more rows to outweigh. This table has 8 streams of uncorrelated normal data whose spread falls to a tenth after row 100, with a level shift of 3 of the new standard deviations at row 600. It counts the shifts found within 250 rows, with the median delay in brackets, and gives the mean `loglik` a row from row 100 on:

| features | 2.4.0 | default | `degrees_of_freedom_prior=d + 2` |
|---:|---:|---:|---:|
| 2 | 8 (6), 1.57 | 8 (8), 1.49 | 8 (6), 1.57 |
| 3 | 6 (16), 2.22 | 8 (60), 2.03 | 8 (18), 2.30 |
| 5 | 0, 3.57 | 2 (148), 3.23 | 8 (35), 3.87 |
| 8 | 0, 2.28 | 0, 5.09 | 8 (118), 6.29 |

So where a stream opens in a loud stretch, set `degrees_of_freedom_prior=d + 2`. It keeps the shrunk correlations. Where the spread falls to three tenths, every shift was found at 5, 8 and 12 features under both counts, 2 to 64 rows later under the default. Dividing each feature by a trailing standard deviation first also removes the cause.

With `covariance_prior` given, `degrees_of_freedom_prior=d + 2` is the model of 2.4.0 and earlier exactly.

**Block-log optimization under `covariance_type="diag"`.** For two or more features, Student's t scale (`ln ψₙ`) and distance (`ln(1 + z²/νₙ)`) logarithms group into `8`-feature products, falling back per feature near overflow while caching `ln(π(κₙ+1)/κₙ)`. Output differs from elementwise sums only by floating-point rounding, within `8·2⁻⁵²·(1 + Σ|terms|)` of the log density. Single-feature and `"full"` specs are unaffected.

**Asymmetric step behavior.** On Adams and MacKay's finance benchmark (`a = 1, b = 1e-4, hazard = 250`, using `degrees_of_freedom_prior=2.0`, `covariance_prior=[2e-4]`, `hazard_rows=250.0`, `max_run=600`), a `10×` spread jump lifts `p_change > 0.5` within `10` rows. `run_mode` dates both step-up and step-down breaks within one row.

### `hmm` — which regime are we in

*API:* [`rheon.spec.hmm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hmm) — *Rust:* [`hmm.rs`](../../crates/rheon-core/src/hmm.rs) — *Outputs:* [fields](../OUTPUTS.md#hmm)

Online Gaussian hidden Markov model filtering latent regime probabilities and stepping state moments and transitions one row at a time.

| property | specification |
|---|---|
| **Use when** | A stream cycles among a known number of recurring latent Gaussian regimes with sticky state transitions; use [`ew_class`](clustering.md#ew_class--gaussian-classification-on-ew_cov-moments) when class values are observed or [`bocpd`](#bocpd--how-long-has-this-regime-lasted) for open-ended breaks. |
| **Inputs & outputs** | `features` (and, for a switching regression, one column in `targets`), `n_components` → `filtered_state<j>`, `predicted_state<j>`, `state`, `loglik`, `coef`, optional `smoothed_state<j>` and `smoothed_for`. |
| **Cost & state** | $O(K^2 + K d^2)$ (`d >= 13` Cholesky fast path) or $O(K d^3)$ (`d < 13`, `"full"`); $O(K^2 + K d^2)$ state (+ smoother ring). |
| **Decay & window** | `half_life` decays transition counts and state moments toward stabilized prior `Psi`; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight=0`; withholds `below_warm_rows` during seeding (`warm_rows=1000` default or `warm_span`). Seeding measures distances in the features' own units, or in units of each one's spread under `init_metric="spread"`. |

Use `hmm` to infer recurring latent regimes whose sequence persists across time via a learned transition matrix. Use [`ew_class`](clustering.md#ew_class--gaussian-classification-on-ew_cov-moments) when a column provides explicit class values. `hmm` runs the same Gaussian emission arithmetic unsupervised over hidden states.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hmm), and output fields in [OUTPUTS.md](../OUTPUTS.md#hmm). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Here *hidden state* means one of `n_components` regimes (distinct from bank state). `hmm` runs Hamilton's forward filter row by row from prior filtered probabilities `p`, emitting all fields except `coef` before learning the row. With state means `μ_l`, covariances `Σ_l`, and transition matrix `Π`:

```math
\begin{aligned}
p_{1,l} &= \sum_k p_k \Pi_{kl} && \text{(predicted state)} \\
f_l &= \mathcal{N}(x \mid \mu_l, \Sigma_l) && \text{(state density)} \\
\text{loglik} &= \ln \sum_l p_{1,l} f_l && \text{(row log-likelihood)} \\
p_l &\leftarrow \frac{p_{1,l} f_l}{\sum_j p_{1,j} f_j} && \text{(filtered state)}
\end{aligned}
```

Each row distributes weight `w·p_l` across states (summing to `w`). Transitions learn from decayed pairwise counts `N_kl` smoothed by Dirichlet pseudo-counts `τ_kl` (`transition_prior`, or `transition_prior · n_components · transition_kl` when `transition` is supplied so the prior centers on it):

```math
\begin{aligned}
N_{kl} &\leftarrow \lambda N_{kl} && \text{(before the row reads } \Pi\text{)} \\
\Pi_{kl} &= \frac{N_{kl} + \tau_{kl}}{\sum_j (N_{kj} + \tau_{kj})} \\
\xi_{kl} &= \frac{p_k(t - 1)\,\Pi_{kl} f_l}{\sum_{a,b} p_a(t - 1)\,\Pi_{ab} f_b}, & N_{kl} &\leftarrow N_{kl} + w \xi_{kl}
\end{aligned}
```

Each state tracks weight `W_l`, mean `μ_l`, and mean-form co-moments `M_l` using `ew_cov`'s Welford step (`δ = x − μ_l`, `a = W_l / (W_l + w·p_l)`, `b = w·p_l / (W_l + w·p_l)`):

```math
M_l \leftarrow a M_l + a b\, \delta \delta^\top, \qquad W_l \leftarrow W_l + w p_l
```

Under `"tied"` or `learn = False`, `Σ_l = M_l + ω_l·I` using fading ridge `ω_l` from `precision_prior`. Under `"spherical"`, each state keeps a single isotropic variance `s_l` forgetting toward a scalar pooled prior via `prior_rows`.

**Partial learning and conjugate priors.** `params` accepts any subset of `"tmc"` (`"t"` transitions, `"m"` means, `"c"` covariances, or `""` to freeze all parameters). `'s'` is refused because initial state probabilities are uniform `1 / n_components`. With supplied `means` and `covs`, `means_weight` sets prior weight in rows (`1.0` default), and `covariance_prior`/`covariance_weight` specify conjugate covariance priors (mutually exclusive with `prior_rows`).

**Fixed-lag smoothing (`smooth_lag`, `smooth_span`).** Setting `smooth_lag = L` (`≥ 1` learned row) buffers `L` likelihood vectors and emits `smoothed_state0 .. smoothed_state{K-1}` alongside `smoothed_for` (clock dtype) once `L` rows arrive. Under `embargo`, a single arriving row can release `0`, `1`, or many held rows, switching `smoothed_state<j>` to `List(Float64)` and `smoothed_for` to `List(<clock>)` (null when zero rows release). Smoothed posteriors never feed back into filtering. Backward steps use each lagged row's own `Π(z)` under `tvtp_coef` (stored in the ring) or the current learned matrix otherwise, anchored at the filter's forward posterior.

Setting `smooth_span = D` replaces row lag with a span of clock units (or a duration on temporal clocks). Each learned row at stamp `p` emits its smoothed probabilities once the model's aged clock reaches `p + D`, emitting `List(Float64)` and `List(<clock>)` in release order. Zero-weight rows do not drain closed spans, while breaks and resets (`session_gap="reset"` or step-back resets) close open rows with the observations learned so far. Under `embargo`, `smooth_span` must exceed the embargo.

Smoother ring bytes count `8·K·(2·L + 2) + 16·L` under `smooth_lag` or `16·K + 40` per row under `smooth_span`, plus `8·K²` per buffered row under `tvtp_coef`. These bytes check against `max_state_bytes` (`256 KiB` default, at most `max_total_bytes`) using overflow-safe sizing and fallible allocation so oversized specs refuse upfront.

**Stabilized covariance forgetting (`"full"`, `"diag"`, `"spherical"` with `learn = True`).** Plain exponential forgetting lets an unvisited state's covariance collapse onto its next single observation, preventing returning regimes from being recognized. Instead, `hmm` uses stabilized forgetting (Kulhavý and Zarrop, "On a general concept of forgetting", Int. J. Control 58(4), 1993) toward a prior target `Ψ` worth `P₀ = prior_rows` rows (default equal to feature count):

```math
\begin{aligned}
W_l &\leftarrow \lambda W_l && \text{(row decay, before the read)} \\
\Sigma_l &= \frac{W_l M_l + P_0 \Psi}{W_l + P_0}
\end{aligned}
```

As `W_l → 0`, the state smoothly reverts to broad prior `Ψ` (matching scikit-learn QDA's `reg_param = P₀ / (W_l + P₀)` without decay). Under `"full"`, `Ψ = diag(√ψ)·R·diag(√ψ)` is the pooled within-state covariance (Friedman's 1989 regularized discriminant analysis, matching `"tied"` and `BayesianGaussianMixture`'s `covariance_prior`), preserving shared cross-feature correlations that a diagonal target shrinks away. Under `"diag"` the target is `diag(ψ)`, and under `"spherical"` it is `ψ·I`.

The shared scale `ψ` and pooled correlation `R` track Huber-winsorized deviations (clipped at `√(c·ψ_i)`) at `10×` the model half-life from the seeded pooled covariances:

```math
\begin{aligned}
e_i &= \sum_l p_l (x_i - \mu_{li})^2, & E_{ij} &= \sum_l p_l (x_i - \mu_{li})(x_j - \mu_{lj}) \\
r_i &= \min\!\left(1,\; \sqrt{\frac{c \psi_i}{e_i}}\right), & c &= 5.646 \\
V &\leftarrow \lambda^{1/10} V + w \\
s_i &\leftarrow s_i + \frac{w}{V}\!\left(\frac{r_i^2 e_i}{\kappa} - s_i\right), & \kappa &= 0.96862 \\
S_{ij} &\leftarrow S_{ij} + \frac{w}{V}\!\left(\frac{r_i r_j E_{ij}}{\kappa} - S_{ij}\right) && \text{(under } \texttt{"full"}\text{)} \\
\psi_i &= \max\!\bigl(s_i,\; 2^{-100} \max_j s_j\bigr) && \text{(}\texttt{precision\_prior} \text{ if every } s_i = 0\text{)} \\
R_{ij} &= \frac{V}{V + P_0} \cdot \frac{S_{ij}}{\sqrt{\psi_i \psi_j}}
\end{aligned}
```

With clip `c = a²` (`a = 2.3761`, retaining `95%` Gaussian efficiency) and consistency factor `κ = E[min(Z², c)]`, `rᵢ·(xᵢ − μᵢ)` limits single-row influence to `c·ψ` per feature. Winsorized correlation stays within `0.0015` of normal, slowing genuine scale shifts to at most `1 + (c/κ − 1)·w/V` per row. Factor `V/(V + P₀)` keeps `R` strictly positive definite (minimum eigenvalue at least `P₀/(V + P₀)`) even after gaps empty `V`. Reading `V` from the last learned row keeps zero-weight rows from distorting `R`.

Accuracy across `10` seeds of `4,000` rows (two regimes, `d` features equicorrelated at `0.8`, contrast `(1, −1, 1, …)`, true-state seed, mean and worst accuracy):

| stream | `h` | decaying ridge | `diag(ψ)` | pooled `Ψ` |
|---|---|---|---|---|
| `d` 8, separation 0.2 | 30 | 0.548 (0.466) | 0.510 (0.428) | 0.926 (0.915) |
| `d` 8, separation 0.2 | 60 | 0.867 (0.588) | 0.621 (0.554) | 0.940 (0.930) |
| `d` 16, separation 0.15 | 60 | 0.591 (0.556) | 0.521 (0.427) | 0.926 (0.915) |
| `d` 4, correlation 0 | 30 | 0.764 (0.587) | 0.899 (0.872) | 0.899 (0.869) |

On steady streams (`h = 400`), all three agree within `0.004`. For a regime returning for `300` rows after `20` half-lives absent (`d = 4`, separation `0.35`), recovery hit `0.16` (ridge), `0.38` (`diag(ψ)`), and `0.97` (pooled) at `h = 30`. At `h = 100`, those reached `0.02`, `0.94`, and `0.98`. A single `(1000, 1000)` outlier on unit-variance data pushed unclipped `ψ` to `500` versus `0.95` with clipping.

**Supplied `means` and `covs` as per-state priors.** When covariances `G_l` are provided, each state forgets toward its own rescaled matrix:

```math
\begin{aligned}
\Sigma_l &= \frac{W_l M_l + P_0 \mathop{\mathrm{diag}}\nolimits(\sqrt{\psi})\, G_l \mathop{\mathrm{diag}}\nolimits(\sqrt{\psi})}{W_l + P_0} \\
e_i &= \sum_l p_l \frac{(x_i - \mu_{li})^2}{G_{l,ii}} && \text{(in units of the given variances)}
\end{aligned}
```

Starting `s` at `1` reads `G_l` verbatim on row `1` while letting `ψ` adapt to global variance drift. On zero-mean regimes differing only in correlation (`0.1` vs `0.8`), learning accuracy rose from `0.79` under `diag(ψ)` to `0.98` with per-state `G_l` ([REGIMES.md](../REGIMES.md#1-does-hmm-recover-the-stream-that-made-it)). Because `G_l` carries weight `prior_rows` permanently, swapped wrong-shape priors hurt recovery (`14/24` vs `24/24` returns, `9%` worse steady-state posteriors). Identical scalar-multiple identity matrices fall back to the pooled target, while distinct diagonal variances keep their shape. Measuring in given-variance units protects tiny variances where a plain `2^-100` `psi` floor would lift entries `2^100` below the largest. Across `144` returning-regime runs (`20`–`500` half-lives absent, checked against hmmlearn's oracle forward filter), stabilized priors recovered `136/144` under `"full"` (vs `60/144` for decaying ridge) and `136/144` under `"diag"` (vs `108/144`).

**Cholesky-factor fast path (`d ≥ 13`, `covariance_type = "full"`).** Below `13` features, each state stores co-moments and re-factors in `d³` time. At `13` or more features, each state stores its Cholesky factor `s·L·Lᵀ` (`s ∈ [1/4, 1]`), stepping via `O(d²)` plane rotations against cached prior `F = diag(√f)·R_f·diag(√f)`. Here `R_f` equals `I` for `diag(ψ)` or `G_l`'s shape when given. States refactor whenever any `f_i` drifts past `1/16` from its target or cumulative `w/V` moves reach `1/64`:

```math
\begin{aligned}
\Sigma_l &= s L L^\top = \frac{W_l M_l + F}{W_l + P_0} \\
f_i &\leftarrow \lambda f_i && \text{(every row, with } W_l\text{)} \\
f_i &\leftarrow \left(1 + \tfrac{1}{32}\right) P_0 \psi_i, \quad R_f \leftarrow R && \text{(when any } f_i \notin [\tfrac{15}{16}, \tfrac{17}{16}] P_0 \psi_i\text{)} \\
s' &= s \frac{W_l + P_0}{W' + P_0} && \text{(on learned row)} \\
L' L'^\top &= L L^\top + \frac{a w p_l}{(W' + P_0) s'}\, \delta \delta^\top && \text{(by plane rotations)}
\end{aligned}
```

Under `diag(ψ)`, quadratic forms stay within factor `16/15` of the exact recursion. Under the pooled target, feature scales stay within `√(1 ± 1/16)`. On `a·aᵀ + 0.3·I` correlated states (`13`–`20` features, `h = 30`), posteriors differed up to `0.27` over `200` rows (`0.33` nats log-density, vs `0.050` under `diag(ψ)`), shrinking to `0.009` by `2,000` rows. Refactors fire roughly every `1.5·(1/16)·h / ln 2` rows (`7` at `h = 50`, `68` at `h = 500`). On arm64 (`2` states, `13`–`32` features), the factor form runs at `1.12`–`1.26×` exact-form time at `h = 20`, `0.84`–`0.97×` at `h = 50`, and `0.57`–`0.83×` at `h = 500`–`1,000`. Relative to the older decaying ridge, stabilized priors take `0.95`–`1.2×` runtime, and pooled targets plus winsorized scale add `1.11×` (`d = 4`), `1.15×` (`d = 12`), and `1.12`–`1.19×` in factor form (`h = 1,000`).

**Markov-switching regression (`targets`).** Given one column in `targets`, each regime regresses it on the terms `z`: an intercept (`fit_intercept`), the `features`, and the target's own last `order` values. A coefficient may switch by regime or be shared (`switching_trend`, `switching_exog`, `switching_ar`), as may the variance (`switching_variance`, default off), as in statsmodels' `MarkovRegression`. Under `order = p` this is the switching intercept autoregression `y_t = ν_s + Σ_i φ_{i,s} y_{t−i} + ε_t`: the lags are terms, so the chain keeps `K` states. The filter is Hamilton's with the regime's regression density, and the row's prediction `pred_<t>` is the regime means weighted by the predicted probabilities, read before the row:

```math
\begin{aligned}
f_l &= \mathcal{N}(y \mid z^\top \beta_l, \sigma_l^2), \qquad \text{pred} = \sum_l p_{1,l}\, z^\top \beta_l
\end{aligned}
```

The parameters are fitted by online EM (Cappé, 2011). The row's complete-data statistic, `s = w·(z zᵀ, z y, y², 1)` for its regime and `w` for the transition into it, is kept as the expectation of its decayed sum given the regime now, `ρ(k)`, and the M-step reads their sum:

```math
\begin{aligned}
r(i \mid k) &= p_i \Pi_{ik} / p_{1,k} && \text{(the regime before, given } k\text{)} \\
\rho(k) &\leftarrow \sum_i r(i \mid k) \bigl(\lambda \rho(i) + s(i, k, y)\bigr), \qquad S = \sum_k p_k \rho(k) \\
R_l(\beta) &= c_l - 2\beta^\top b_l + \beta^\top G_l \beta, \qquad
P_l(\beta) = r \Bigl[ \bigl(\bar z_l^\top (\beta - \bar\beta_l)\bigr)^2 + \sum_{j \in \text{slopes}} v_j (\beta_j - \bar\beta_{lj})^2 \Bigr] \\
\beta_l &= \arg\min_\beta \; R_l(\beta) + P_l(\beta), \qquad
\sigma_l^2 = \frac{R_l(\beta_l) + P_0 \psi_l}{n_l + P_0}
\end{aligned}
```

with `r = precision_prior`, a ridge toward the prior's coefficients `β̄`, and `P₀ = prior_rows` (default 1) rows at a prior variance `ψ`: the given `coefs` and `variances`, or the start's fit. Shared coefficients beside switching variances are solved with each regime's `R_l + P_l` weighted by `1/σ_l²` at the variances in force.

`z̄_l` is the mean of the terms in regime `l`, 1 for the intercept, so the ridge pulls the regime's level at its own mean, as `r` rows there on the prior's line would. Moving a feature's zero (or the target's, under `order`) therefore changes the intercepts and nothing else, except under a shared intercept beside a slope that switches (below). A ridge on the intercept itself would pull the level at `x = 0`, which for a feature near 1,000 with a spread of 1 also pulls the slope with about `r·1,000²` rows. With `fit_intercept=False` the line passes through 0 by definition, and only the sum over the slopes is left of `P_l`. An intercept shared by regimes whose slopes differ makes their lines cross at `x = 0`, so that model does depend on the feature's zero. `v_j` is the weighted variance of feature (or lag) `j` about each regime's own mean, pooled over the regimes and decayed as the fit is, or its mean square with `fit_intercept=False`. It makes `r` a count of rows for the slopes too, as scikit-learn's `Ridge` on standardized features does. A feature multiplied by 1,000 has slopes 1,000 times smaller and the same predictions. A slope on its own, over `n` rows as spread as `v_j`, is `n/(n + r)` of the way from the prior's to the least squares'. A feature with no spread keeps the prior's slope. The variance is the spread about the regime's fit, so it leaves `P_l` out.

**A feature may be far from 0.** The model holds raw sums, and sums far from their origin lose digits to rounding. So each feature's sums are taken about its middle value in the start, or its first learned value where `coefs` are given, and a lag's likewise. Under given `coefs` the first learned row should be an ordinary one. If its value of a feature is more than about a million of that feature's spreads from the rest, the feature's slope stays at the given one for the life of the stream. The intercept takes the shift up, and `coef` is still reported about 0. An epoch clock or a price keeps its slope, and a constant feature's sums are exactly 0. This holds where the intercept switches, or the feature's slope is shared. Beside a shared intercept a slope that switches has its origin at 0, where the regimes' lines cross, and so has every feature with `fit_intercept=False`: keep those within about `10⁵` of their own spreads of 0. The rounding there grows as the square of the distance. Beside a shared intercept, a start of 200 rows was within `10⁻⁷` of a standard error of the same passes in 50 digits at `10³` spreads, and within `10⁻⁴` at `10⁵`. At `10⁶` rounding kept its passes moving to the last one allowed.

The origin does not move after that, so a feature can drift away from it. Under a half-life of 300 rows, a feature of spread 1 at `10⁵` from the origin moved a prediction by at most 0.003, and at `10⁶` by up to 0.6, on a target of spread 2. Further out the spread is not told from a constant's, whose sums' rounding can leave as much, and the slope stays at the prior's. That is where the feature's variance in a regime is under `(16 + 4N)·2.2e-16` of its mean square about the origin. `N` counts the rows whose rounding the regime's sums carry: the decayed count of rows it learned. Every row with a null target, or one the model could not read, adds one more until as many learned rows have come. After `T` such rows the limit is about `1/√(4Tε)` spreads (`ε = 2.2e-16`), 34,000 after a million. The limit is `1.6·10⁶` spreads at that half-life, and without decay 34,000 after a million rows, for a regime that learned them all. A clock in seconds, at rows a second apart and a half-life of 300, is `10⁵` spreads from its start after 1.4 years and at the limit after 22.

Without `coefs` and `variances`, the model holds `warm_rows` (or `warm_span`) learned rows, starts the regimes from a pooled fit by binning the rows on their residuals, and runs batch EM (the forward-backward pass) over them to convergence before its first output. The rows' own likelihood does not say when that is. The decay and the priors weigh in the fit and not in it, so it can fall while the fit still improves. Each pass does increase the expected log-likelihood it is formed from. Near the end each gain is a fixed share `ρ²` of the one before. So after a gain `g` the likelihood still to come is `g/(1 − ρ)`, half the squared distance to the maximum in standard errors. The passes end when that is within the likelihood's rounding, when a gain is within the arithmetic's own rounding, or after 1,000 passes. The model goes on from the fit it has. It counts a solve failure where that fit is not within a thousandth of a standard error of its maximum: more than `5·10⁻⁷` still to come at the last pass, or a rounding that size.

A start can take all 1,000 passes where the rows say little about what tells the regimes apart. Two regimes nearly equal, or more regimes than the rows have, do that. So does a shared coefficient that differs between the regimes in the rows. The rounding is that size for a feature about `10¹¹` of its spreads from 0, or `10⁵` without an intercept, at a slope of ordinary size.

At given parameters `ρ` is the exact smoothed expectation of the decayed statistic, and the filter matches statsmodels' `MarkovRegression.filter` to `1e-14` in the probabilities and the log-likelihood, `2.3e-12` under `exog_tvtp`. What the online fit gives up against batch maximum likelihood: each row's statistic is read at the parameters in force when the row came, and is never revisited. Without decay, on 20 simulated streams of 5,000 rows (300 to the start), the online estimates were within 0.16 of statsmodels' standard errors at the median. They were within 2.2 at worst, where the regimes overlapped most. The start's batch fit over 2,000 rows was within 0.10. Like any EM it finds a local optimum, and the regimes may come out in either order. Hamilton's mean-form autoregression (`MarkovAutoregression`), whose chain runs over `K^(p+1)` joint states and whose M-step has no closed form, is not offered.

Each row costs two M-steps, one for the row's read and one for the fit it writes to `coef`, and the update of `K²` statistics of `D = m(m + 1)/2 + m + 2` numbers. At two regimes, two features and an intercept that all switch, a learned row measured 770 ns of processor time, and 890 ns under a shared intercept, on an Apple laptop with other work on it (a load of 5). With `learn = False` neither M-step is needed: that measured 180 ns a row, about half the Gaussian `hmm` on two features. The state holds `8·(2Km + 2K + p + 2 + K²D + K + m + K³)` bytes beside the chain's: the `K²D + K + m` only where it learns, the `K³` only without `exog_tvtp`. That is 800 bytes at two regimes and four terms with no lags (808 bytes where one of them is a lag). It counts against `max_state_bytes`. `coef` holds each regime's coefficients, then its variance.

#### Example

**Beat an oracle nearest-center rule by learning regime persistence.** Two overlapping blobs switch with probability `0.005` per row. `hmm` achieves `92%` state accuracy versus `85%` for the nearest true center:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a sticky two-state Markov chain (0.5% switch chance) over two overlapping blobs.
rng = np.random.default_rng(12)
n = 6000
state = np.zeros(n, dtype=int)
for i in range(1, n):                                         # 0.5% per-row regime switch probability
    state[i] = 1 - state[i - 1] if rng.random() < 0.005 else state[i - 1]
centers = np.array([[-0.75, -0.75], [0.75, 0.75]])            # overlapping unit-variance blobs
xy = centers[state] + rng.standard_normal((n, 2))
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "truth": state}).write_parquet("states.parquet")

# Filter online and compare against an oracle nearest-center rule over the last 5,000 rows.
hidden = rp.spec.hmm("hidden", features=["x", "y"], n_components=2, precision_prior=1e-2,
                     warm_rows=500, half_life=float("inf"))
rows = pl.scan_parquet("states.parquet").rheon.fit_predict([hidden]).collect().unnest("hidden").tail(5000)
right = (rows["state"] == rows["truth"]).mean()               # account for arbitrary state numbering
nearest = ((rows["x"] + rows["y"] > 0).cast(pl.Int64) == rows["truth"]).mean()   # oracle nearest true center
print(f"rows in their true state: the filter {max(right, 1 - right):.2f}, the nearest true center {nearest:.2f}")
```

```text
rows in their true state: the filter 0.92, the nearest true center 0.85
```

Because `hmm` carries prior evidence through its learned transition matrix, isolated draws landing closer to the other cluster do not flip the inferred state.

#### See also

Guides and related models:

- Set sticky transition priors and guard against outliers in [Keep `hmm` states on their regimes](../how-to/keep-hmm-states-on-their-regimes.md).
- [`ew_class`](clustering.md#ew_class--gaussian-classification-on-ew_cov-moments): supervised Gaussian classes with explicit class values.
- [`kmeans`](clustering.md#kmeans--exponentially-weighted-k-means): seeding initialization (`init`) shared with `hmm`.
- [`bocpd`](#bocpd--how-long-has-this-regime-lasted): posterior over regime duration rather than recurring states.
- [Keeping a covariance invertible: four words](clustering.md#keeping-a-covariance-invertible-four-words): how `precision_prior` compares with other covariance regularizers.

#### Notes

**Reference parity.** Per-row filtered posteriors and consecutive-state joints match an independent reference built from hmmlearn's `GaussianHMM` and scipy Gaussian densities, and seeding matches scikit-learn as in `kmeans`. See [Does `hmm` recover the stream that made it?](../REGIMES.md#1-does-hmm-recover-the-stream-that-made-it) for recovery rates under both data seeding and supplied covariances.

### `hawkes` — how much does each event excite the next?

*API:* [`rheon.spec.hawkes`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hawkes) — *Rust:* [`hawkes.rs`](../../crates/rheon-core/src/hawkes.rs) — *Outputs:* [fields](../OUTPUTS.md#hawkes)

Multivariate self-exciting Hawkes point process estimating each node's base rate and cross-excitation kernel weights in closed form.

| property | specification |
|---|---|
| **Use when** | Bursty event streams (trades, alerts, failures) self- and cross-excite subsequent arrival intensities across one or more nodes; use [`bocpd`](#bocpd--how-long-has-this-regime-lasted) for regime shifts in continuous features. |
| **Inputs & outputs** | `targets` (event marks, refuses `features`), `kernel_decays` or `kernel_half_lives` → `intensity_<t>`, `coef`. |
| **Cost & state** | $O(p^3)$ solve per row ($p = 1 + D U$ terms); $O(p^2)$ compact Gram reconstruction (+ optional event/clock window ring). |
| **Decay & window** | `half_life` decays the least-squares contrast; supports exact `window_events` and `window_size` within `max_state_bytes`. |
| **Warm-up & gates** | Default `min_weight=0` with `max_error_inflation=sqrt(2)` active; withholds `not_identified` until every node excites linearly independent terms. |

Use `hawkes` on bursty event streams—trades, messages, failures—where arrivals temporarily boost subsequent arrival rates. Each target column represents a node, and positive values mark events of that magnitude (`1` for a single event, or a count/mark). Every row emits each node's expected intensity (events per clock unit) evaluated immediately before the row's events from prior history.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hawkes), and output fields in [OUTPUTS.md](../OUTPUTS.md#hawkes). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `features` (refused). Row weight acts strictly as an inclusion indicator (`> 0` learns, `0` skips): zero-weight rows do not advance clocks, enter windows, or add to `weight_sum`, while still reading pre-row intensity.

#### The update

Let `R_ju` be node `j`'s decayed excitation at kernel decay `β_u`, `φ = (1, R)`, and `λ_i = θ_iᵀ φ`. Over clock step `d`, `f = λ` is the decay factor (`γ = ln 2 / half_life`):

```math
\begin{aligned}
R_{ju} &\leftarrow e^{-\beta_u d} R_{ju}, & b &\leftarrow f b, & Q &\leftarrow f Q, & G_{00} &\leftarrow f G_{00} + \frac{1 - f}{\gamma} \\
\text{for each } & \text{node } j \text{ with event mark } m_j \text{ (from } R \text{ before the row's events):} \\
b_j &\leftarrow b_j + m_j \phi, & Q_{jl} &\leftarrow Q_{jl} + m_j m_l, & R_{ju} &\leftarrow R_{ju} + m_j \beta_u \\
G_{0a} &= \frac{\beta_a b_{j(a)}[0] - R_a}{\beta_a - \gamma} \\
G_{ab} &= \frac{\beta_a b_{j(a)}[b] + \beta_b b_{j(b)}[a] + \beta_a \beta_b Q_{j(a)j(b)} - R_a R_b}{\beta_a + \beta_b - \gamma} \\
\theta_i &= G^{-1} b_i
\end{aligned}
```

`θ_i` solves the exponentially weighted least-squares contrast `Σ_i ∫ λ_i² dt − 2 ∫ λ_i dN_i`. Because `G` reconstructs from `b` and `Q`, state stores `8 (k + D (1 + k) + D (D + 1) / 2 + 2)` bytes for `D` nodes and `k = D U` kernels. That totals `64` bytes for `1` node and `2` decays, or `200` bytes for `2` nodes and `3` decays.

#### The kernels, and a temporal clock

Specify kernels either as decay rates per clock unit (`kernel_decays=[1.0, 5.0]`) or half-lives (`kernel_half_lives=[0.5, 2.0]`, where `β = ln 2 / half-life`). On temporal clocks, pass half-lives as durations alongside `window_size` and `gap_cap` (for example, `kernel_half_lives=["500ms", "2s"]`, `window_size="5m"`, `gap_cap="1h"`). Temporal clocks convert nanosecond differences to seconds, matching an equivalent numeric-second clock to the bit on exact binary fractions (like quarter seconds) and within `1e-13` otherwise. **On temporal clocks, output rates are always per second** (matching `holt`'s trend): `intensity` and `mu` are events per second, while branching ratios `alpha` are dimensionless counts. Term names preserve the input convention (`alpha_<j>_beta2` for decays, `alpha_<j>_h500ms` for half-lives).

#### Example

**Recover true Hawkes base rate and branching ratio online.** Simulate one node via Ogata's thinning (`mu = 0.5`, `α = 0.6`, `β = 2`) and compare fitted coefficients to truth:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a 1-node Hawkes process (mu=0.5, alpha=0.6, beta=2.0) by Ogata thinning.
rng = np.random.default_rng(3)
t, excite, times = 0.0, 0.0, []
while t < 5_000.0:
    # Draw next candidate arrival from current upper-bound intensity.
    bound = 0.5 + excite
    step = rng.exponential(1 / bound)
    excite *= np.exp(-2.0 * step)
    t += step
    # Accept candidate proportional to exact decayed intensity.
    if rng.uniform() * bound <= 0.5 + excite:
        times.append(t)
        excite += 0.6 * 2.0
pl.DataFrame({"t": times, "event": 1.0}).write_parquet("events.parquet")

# Fit least-squares Hawkes with known kernel decay and no forgetting.
model = rp.spec.hawkes(
    "h", targets=["event"], kernel_decays=[2.0], clock="t", half_life=float("inf"), gap_cap=1e9
)
bank = rp.ModelBank([model])
bank.fit(pl.scan_parquet("events.parquet"))

# Compare learned base rate (mu) and branching ratio (alpha) against ground truth.
coef = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
print(f"mu: true 0.50, found {coef['mu']:.2f}")
print(f"alpha: true 0.60, found {coef['alpha_event_beta2']:.2f}")
```

```text
mu: true 0.50, found 0.51
alpha: true 0.60, found 0.59
```

#### See also

Related event and regime models:

- [`bocpd`](#bocpd--how-long-has-this-regime-lasted): posterior age of the current regime.
- [`seqtest`](#seqtest--a-sequential-test-of-a-sign-by-betting): anytime-valid evidence comparing event rates or signs.

#### Notes

**Parity with `tick`.** `hawkes` minimizes `tick`'s `ModelHawkesSumExpKernLeastSq` contrast (up to division by event count). Coefficients agree within `4e-14` of the largest term across `1`–`3` nodes and `1`–`3` decays on full-history and hard-window fits. Decayed fits (absent from `tick`) are verified directly against explicit pairwise event sums.

**Identification gate (`not_identified`).** Identical-timestamp nodes make `G` ill-conditioned (near `1e14`), and unexcited nodes yield zero columns in `G`. Intensities withhold as `withheld_reason = "not_identified"` whenever a diagonally scaled pivot of `G` falls below `1e-10`. Under hard windows, intensities withhold identically whenever a node holds zero prior events (tracked via exact event counts, zeroing cleared sums on last-event exit).

**Noise gate (`max_error_inflation`, `error_inflation_form`).** Under the default `error_inflation_form="bound"`, each node withholds intensity as `above_max_error_inflation` until $`\sqrt{1 + p / (n - p - 1)} \le \texttt{max\_error\_inflation}`$ (default $`\sqrt{2}`$, infinite while $`n \le p + 1`$), where $`p = 1 + D' U`$ counts parameters for active nodes $`D'`$ and $`n`$ is the effective event count. Without decay or under a window, $`n = (\sum m)^2 / \sum m^2`$ is mark-weighted Kish size. Under exponential decay ($`\gamma = \ln 2 / \texttt{half\_life}`$), tracking $`Q_2 = \sum w^2 m^2`$ alongside $`b_0 = \sum w m`$, $`Q = \sum w m^2`$, and $`G_{00} = \int w\,dt`$ gives $`n = \min\bigl(b_0^2 / Q_2,\; (2 / (2 - \gamma G_{00})) \cdot b_0^2 / Q\bigr)`$, matching Kish size in steady state and decaying smoothly to zero during silence. Under `error_inflation_form="in_sample"`, the gate checks $`\sqrt{1 + p / n}`$ with $`n = b_0^2 / Q`$.

**Event windows and clock windows.** `window_events = W` keeps the last `W` event rows, and `window_size = D` keeps events in `(T − D, T]` (mutually exclusive). `window_size` accepts numeric clock units, row counts without a clock, or durations, observing quiet intervals without distorting exposure. Exiting rows reverse their exact contribution via two-block excitation sums without growing-exponential rescaling. Subtracting a mark rounds near `ε` times its square, so sums rebuild from the ring whenever an exiting squared mark exceeds `2^25` times the node's remaining sum. That removes all drift from a `1e8` mark (which otherwise skewed intensities up to `6.9×`). Storing inter-row gaps rather than cumulative float timestamps preserves small `0.25` steps even past `1e16` (`1e16 + 0.25` rounds to `1e16`). Hard-window fits match `tick` within `1e-14`.

**Window boundary (`closed`).** Eviction uses exact raw timestamps matching Polars' `rolling_*_by(closed=)`: `closed = "right"` (default) keeps `(T − D, T]` (dropping age `D`), `closed = "both"` keeps `[T − D, T]`, and `"left"`/`"none"` are refused.

**Window weights.** Under a window, `weight_sum` and `min_weight` reflect event-row weights prior to the current row's eviction (matching pre-decay weights). Non-event rows are neither stored nor counted. Ensure `min_weight` does not exceed the maximum weight a window can hold.

**Memory bounds (`max_state_bytes`).** Window rows take `8 (2 + D + k)` bytes (`40` bytes for `1` node, `2` decays), plus `32` bytes per timestamp under `window_size`. With `window_events`, state validates upfront against `max_state_bytes` (`256 KiB` default, at most `max_total_bytes`), warning past half and refusing past the cap. Default `256 KiB` holds ~`6,551` rows (`1` node, `2` decays) or `3,273` (`2` nodes, `3` decays). With `window_size`, live bytes are checked per row: warning once past half and stopping with an error before exceeding the cap. Specs exceeding the cap with zero events are refused upfront.

## Where to go next

Return to [Models](../MODELS.md) for shared spec parameters, notation, and warm-up gates, or check [OUTPUTS.md](../OUTPUTS.md) for every field each model writes.

- [Regression models](regression.md) — ridge, RLS, lasso, Kalman filters, Huber, quantile, expectile, SGD, PA, FTRL, factorization machines, GLMs, Tobit censored regression, and isotonic calibration.
- [Forecasting, kernels, and trees](forecasting-and-trees.md) — Holt-Winters, AR, SARIMA, VAR with Granger tests, dynamic factors, kernel ridge, nearest neighbors, incremental trees, forests, rules, and bagging.
- [Covariance, moments, and dependence](covariance-and-moments.md) — EW covariance, streaming PCA, higher-order moments, wide screening, equicorrelation, block and spot realized covariance, audits, spectra, and nonlinear dependence.
- [Volatility, distributions, and sketches](volatility-and-distributions.md) — GARCH, DCC, realized jump tests, power variation, parametric densities, t-digest, and DDSketch.
- [Clustering and classification](clustering.md) — online clusters, Gaussian and naive Bayes classifiers, multinomial and ordinal regression, nearest neighbors, incremental trees, forests, bagging, and boosting.
- [Bandits and anomaly detection](bandits-anomalies.md) — contextual bandits and streaming anomaly detectors.
