<!-- kind: explanation -->
# The robust scale and the refit of the first rows

When fitting `huber`, `quantile`, or `sgd(loss="huber")`, protecting coefficients from outliers requires more than a bounded loss function. This guide explains how rheon estimates residual scale robustly in one pass, why it refits each target's opening rows, and the responsiveness trade-off a robust scale makes during a level shift.

**A robust streaming model needs two parts: a capped-influence loss and an outlier-proof scale for its cutoff.** Under ordinary least squares, one row off by 50 pulls on the slope as hard as 100 rows off by 0.5 and dominates squared loss by a factor of 10,000. Huber loss caps each row's pull beyond a threshold of `huber_delta` residual scales. That threshold filters outliers only if the outliers themselves cannot inflate the scale. Both `huber` and `sgd(loss="huber")` therefore default to a robust scale, and `quantile` always sizes its smoothing band with it. That scale is the MAD (median absolute deviation): the exponentially weighted median of absolute [residuals](../GLOSSARY.md#fitting-a-model) divided by $\Phi^{-1}(3/4) \approx 0.6745$, matching the standard deviation under normal errors. `quantile`'s residuals are centered near its level rather than at 0, so it reads their absolute deviations from their own median, from a sketch that keeps their signs.

**In a single pass, that scale must also recover from noisy early rows.** Once a target learns its opening rows, rheon performs a one-time batch [refit](../GLOSSARY.md#fitting-a-model) to convergence and rebuilds the scale from the converged residuals.

Parameter details for `huber_delta`, `huber_scale`, `huber_scale_half_life`, `huber_refit_rows`, `quantile_refit_rows`, and `refit_budget` live in the API docs for [`rheon.spec.huber`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.huber), [`rheon.spec.quantile`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.quantile), and [`rheon.spec.sgd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgd). Model update equations appear in MODELS.md under [`huber`](../models/regression.md#huber--robust-regression), [`quantile`](../models/regression.md#quantile--robust-regression), and [`sgd`](../models/regression.md#sgd--stochastic-gradient-descent).

## Huber's loss, and the weights it implies

**Huber loss is quadratic for small residuals and linear beyond a cutoff.** Letting $u = e / \sigma$ be the residual $e$ scaled by $\sigma$ and $\delta$ be `huber_delta`:

```math
\rho(u) = \begin{cases}
\dfrac{u^2}{2}, & \lvert u \rvert \le \delta \\[6pt]
\delta \lvert u \rvert - \dfrac{\delta^2}{2}, & \lvert u \rvert > \delta
\end{cases}
\qquad
\psi(u) = \rho'(u) = \mathop{\mathrm{clip}}\nolimits(u, -\delta, \delta)
\qquad
w(u) = \min\!\left(1, \frac{\delta}{\lvert u \rvert}\right)
```

The derivative $`\psi(u)`$ measures a row's pull on the fit and caps at $`\pm\delta`$. Rewriting $`\psi(u) = w(u)\,u`$ turns Huber regression into iteratively reweighted least squares (IRLS). Batch solvers loop — fitting, recomputing residuals, and reweighting — until coefficients converge. The default cutoff $`\delta = 1.345`$ preserves 95% of least squares' statistical efficiency under standard-normal noise $`Z`$, given by $`(2\Phi(\delta) - 1)^2 / \mathbb{E}[\psi(Z)^2]`$.

**Online, each row receives one weight computed from the pre-update fit.** Weighting each row once keeps updates [out-of-sample](../GLOSSARY.md#fitting-a-model) and lets `huber` and `quantile` keep compact [running sums](../GLOSSARY.md#fitting-a-model) instead of raw history (apart from the opening refit buffer). Meanwhile, `sgd` keeps no sums and takes per-row gradient steps. Online fitting therefore acts like a single IRLS pass whose underlying fit improves as data arrives: early rows get weights from a rough fit, while later rows get weights from an accurate one.

## Why the scale must be robust

**An RMS residual scale breaks down because outliers inflate the very cutoff meant to suppress them.** The benchmark reports median slopes across five seeds of $y = 1000 + 2x + 0.5\varepsilon$ over 20,000 undecayed rows in one pass (`huber_refit_rows=0`). A fraction of rows with $x > 0$ are shifted up by 50, compared against statsmodels' converged batch `RLM`:

| outliers | least squares | `huber_scale="mad"` (default) | `huber_scale="rms"` | statsmodels `RLM` (MAD scale) |
|---|---|---|---|---|
| none | 1.999 | 1.999 | 2.000 | 2.000 |
| 1% | 2.415 | 2.008 | 2.057 | 2.008 |
| 5% | 4.050 | 2.040 | 2.675 | 2.039 |
| 12.5% | 6.975 | 2.124 | 4.882 | 2.124 |

RMS scale fails in two ways during a single pass. First, initial residuals sit near the target's raw level (~1,000) while the intercept starts near 0, and without [decay](../GLOSSARY.md#time) those huge early residuals pollute RMS forever. Second, outliers inflate RMS directly, letting even more outliers pass at full weight. By contrast, a weighted median ignores outlier magnitude once the fit finds the level, staying intact until half the weight sits on outliers.

**The slight residual bias at 1% and 5% contamination belongs to Huber loss itself.** Even down-weighted outliers retain roughly $1.345 \cdot 0.5 / 50 \approx 0.013$ of a normal row's weight, and hundreds of one-sided outliers accumulate. Median regression — which uses only the sign of residuals outside its band — shows similar bias, landing at 2.03 against a true slope of 2 in [`huber`'s example](../models/regression.md#huber--robust-regression).

## How a stream keeps a median

**Before a target's refit triggers, rheon computes the exact weighted MAD from the buffered residuals.** Because subsequent decay multiplies every buffered row's weight by the same factor, their relative weights stay fixed once inserted. Residuals live in a weighted order-statistic tree so exact median queries run in logarithmic time, yielding the decayed scale estimate:

```math
\hat{\sigma}_{\text{MAD}} = \frac{\mathop{\mathrm{median}}\nolimits_w(\lvert e_i \rvert)}{\Phi^{-1}(3/4)} \approx \frac{\mathop{\mathrm{median}}\nolimits_w(\lvert e_i \rvert)}{0.6745}
```

**After the refit — or whenever refitting is disabled or aborted — a compact per-target quantile sketch tracks the median within 0.78%.** Each octave (factor of 2) splits into 64 equal-width buckets spanning up to 16 octaves around the median (a range of 65,536×). Residuals outside that range fold into the outermost bucket on their side while keeping their full weight, so an extreme `1e200` value uses zero extra RAM. Total sketch memory stays under ~9 KB per target.

**The 0.78% error bound holds unless folded residuals cross the median.** That occurs when initial residuals at the raw target level exceed 65,536× the noise scale, leaving the median elevated until later rows outweigh the opening burst.

**Updating the sketch takes 14 to 32 ns per target per row.** This was benchmarked against `"rms"` on 20 features and 10 targets over 100,000 to 200,000 rows on an Apple M4 Pro under background load. The MAD sketch added 14 to 17 ns per target per row in `huber`, and 20 to 32 ns in `sgd(loss="huber")` (roughly half of a 20-feature `sgd` row).

**With refitting enabled, rescaling a target's units preserves scale and slope up to floating-point rounding.** Because fixed log-spaced bucket edges align only under power-of-two scaling, switching units from kilograms to grams shifts residuals across bucket boundaries by up to one bucket (1.6%). During refitting, rheon anchors the sketch unit to the exact median of converged residuals, making the bucket grid scale-equivariant. Before the refit, the exact tree needs no unit. We tested `huber` and `quantile` at levels up to `1e9` with an initial residual `1e-6` of noise. Measured in noise standard deviations with unit roundoff $`u`$, the worst gap in scale or slope stayed within $`10\,u\lvert y \rvert_{\max}`$ under scaling by 3 and $`178\,u\lvert y \rvert_{\max}`$ under level shifts.

**Anchoring the sketch on arrival is unsafe because early residuals may be tiny and inherit rounding from the target's level.** Locking bucket edges to the first residual would freeze up to one bucket of unit-scaling discrepancy permanently. With refitting disabled, buckets therefore stay fixed, allowing up to one bucket difference across non-power-of-two rescalings. Across 50 heavy-tailed 1,500-row streams at a 300-row [half-life](../GLOSSARY.md#time), scaling targets by 1e±3 or 1e±6 shifted `huber` predictions by up to 0.4% of target spread. For `quantile` (whose smoothing band depends on scale), shifts reached 4.4%. Scaling by any power of two changes nothing.

**Rows are never down-weighted until a target establishes a positive scale.** That holds before the first nonzero residual, while at least half the MAD weight sits on exact zeros, or while every `"rms"` residual is zero. Until then, there is no empirical scale to judge outliers against. Assuming a fallback scale of 1 would treat unit-scale targets properly while aggressively clipping targets measured in millions and never clipping targets in millionths.

## The streams one pass leaves captured

**Median accuracy across seeds hides individual streams whose opening rows get captured by outliers.** Call a stream *captured* if its final slope ends more than 0.05 away from batch `RLM`. At 12.5% outliers, one-pass `huber` matched `RLM` within 0.002 on the median 20,000-row stream — yet 13 of 40 streams ended captured, with the worst off by 0.43.

**Scale feedback is what locks a stream into capture.** During the opening rows, the unrefined fit behaves like least squares and bends toward early outliers. The MAD then measures residuals around that pulled fit, keeping the cutoff artificially wide so later outliers keep entering near full weight. Without decay, the fit never escapes.

This snippet compares least squares, one-pass `huber`, and default refit `huber` on a captured 2,000-row stream with ~12.5% one-sided outliers:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Generate 2,000 rows: y = 1000 + 2x + noise, with ~12.5% shifted +50 where x > 0.
rng = np.random.default_rng(6)
n = 2_000
x = rng.standard_normal(n)
y = 1000.0 + 2.0 * x + 0.5 * rng.standard_normal(n)
wild = (rng.random(n) < 0.25) & (x > 0)
y[wild] += 50.0
pl.DataFrame({"x": x, "y": y}).write_parquet("captured.parquet")

# Compare equally weighted least squares, one-pass huber, and default refit huber.
common = dict(targets=["y"], features=["x"], half_life=float("inf"))
specs = [
    rp.spec.ewridge("least_squares", **common),
    rp.spec.huber("one_pass", huber_refit_rows=0, **common),  # disable initial refit
    rp.spec.huber("refit", **common),                         # refit the first rows (default)
]
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("captured.parquet"))
# Print estimated slopes alongside the true slope of 2.
print(f"outliers: {wild.mean():.1%}; the true slope: 2")
for r in bank.coef().filter(pl.col("term") == "x").iter_rows(named=True):
    print(f"{r['spec']}: slope {r['coef']:.2f}")
```

```text
outliers: 12.6%; the true slope: 2
least_squares: slope 6.87
one_pass: slope 3.01
refit: slope 2.12
```

One-pass `huber` blocks much of the pull yet still finishes a full unit above the true slope (`3.01`), whereas refitting lands at `2.12`. Batch `RLM` gives `2.13` on the exact same rows, confirming that the remaining `0.12` is Huber's intrinsic bias at this outlier share.

## The refit of the first rows

**When a target's refit runs (at `huber_refit_rows` learned rows where a count is given), `huber` runs batch IRLS to convergence on the buffered rows.** It then rebuilds the target's running sums using the converged weights, rebuilds its MAD sketch from the converged residuals, and resumes streaming online. The refit executes after predicting that row, affects only that target, and leaves the [solve](../GLOSSARY.md#fitting-a-model) schedule (`solve_every`) untouched. Similarly, `quantile` refits at `quantile_refit_rows` via Newton steps on its smoothed check loss and rebuilds its running sums, while `sgd(loss="huber")` replaces its coefficients and rebuilds its scale directly.

**By default `huber` and `sgd(loss="huber")` refit when the buffered rows determine the fit, not at a fixed count.** It is tried at $`\max(2k, 16)`$ learned rows for $`k`$ coefficients (the intercept counted) and again at each doubling; each try converges and hands its fit and scale to the stream, and the buffer stays open until a try's rows settle the fit. Each row's leverage is read at the estimate's own variance per row, in units of its scale. The rows settle the fit when every leverage is at most $`1/16`$ (or no more than one row in 20 exceeds $`1/32`$) and their Kish count is at least 16 per degree of freedom at that variance. A leverage of $`1/16`$ is a standard error of the row's fitted value of a quarter of its noise, so no row decides the fit. The rows must also agree with themselves. Those before the last try and those since are fit apart, each with its own scale. The try is kept only where the two fits differ by no more than chance: a chi-square test on the coefficients at 5%, its variance the weighted fit's own at any unit or decay of the weights. Rows that depend on each other make that variance too small, so on a persistent series the test refuses more often and the refit commits on more rows: the safe direction, paid in the tries' cost and the buffer held. Outliers that sit in the first rows alone leave a fit that is well determined and wrong for the rows that follow, and the leverages cannot see them. This test does. The variance is Huber's $`E[\psi^2] / (s\,E[\psi'])^2`$, about 1.05 on normal noise. Outliers increase it, because Huber's weights read them as rows that carry no information, and the refit waits for more rows. Under decay a try is also kept once the rows of the last try keep under 7.5% of their weight. That fade must be spread over the rows since that try: the row midway through them keeps at least the square root of the last try's share. A single gap in the clock fades every earlier row at once, and the rows after it wait for the leverages and the agreement, as a fresh start's do. The buffer never holds more rows than the group's `max_state_bytes` allows (256 KiB by default, $`(k + 26) \cdot 8`$ bytes a row under the MAD: 1,213 rows at one feature), and the last try it holds is kept whatever it reads. Where that room is under two rows a coefficient (from 116 features at the default), the default leaves the refit off and the bank says so. On the stream below, one feature commits at 128 to 512 rows (256 on most seeds), and five features at 256 to 1,024. Explicit counts work at any feature count up to $`2^{20}`$ rows.

**`quantile` refits once, at $\max(500, 10k)$ rows for $k$ features, off above 100 features.** A try the stream keeps stays in it for good, so a kept fit must not depend on where the passes happened to stop. The smoothed check loss's Newton passes over a few dozen rows stop inside their convergence tolerance at a different pass when a constant is added to the target. A try kept that early would carry the difference into every later prediction: hundreds to thousands of units in the last place of the target's level, measured over 50 streams. A single refit of 500 rows moves it by a few. `quantile` rejects positive counts below three rows per coefficient (matching its initial least-squares warm-up, which tracks Kish's effective count of raw weights).

**Rebuilding the scale alongside the coefficients is essential.** Refitting coefficients alone over 200 rows of a captured stream temporarily matched `RLM`, only to drift back within 300 rows because the stale MAD kept the cutoff wide. Rebuilding both coefficients and scale kept the fit within 0.003 of `RLM` through the end of the stream.

**Refitting must cover the opening rows rather than a trailing buffer.** Extra passes over recent rows cannot undo bad weights already baked into undecayed early sums or a widened initial scale. In simulation, three extra passes over a 256-row trailing buffer closed less than half the gap to batch `RLM` at 12.5% outliers.

**Refitting eliminates capture across moderate to heavy contamination in `huber`.** Each cell counts streams (out of 40 seeds of the stream in [Why the scale must be robust](#why-the-scale-must-be-robust)) ending more than `0.05` and more than `0.25` from `RLM`, followed by the worst slope gap:

| outliers | 20,000 rows, `huber_refit_rows=0` | 20,000 rows, 500 (default) | 2,000 rows, 0 | 2,000 rows, 200 | 2,000 rows, 500 | 2,000 rows, 1,000 |
|---|---|---|---|---|---|---|
| 5% | 0 and 0 of 40; worst 0.014 | 0 and 0; 0.001 | 4 and 0; 0.17 | 0 and 0; 0.004 | 0 and 0; 0.003 | 0 and 0; 0.003 |
| 10% | 6 and 0; 0.19 | 0 and 0; 0.004 | 12 and 6; 0.49 | 0 and 0; 0.008 | 0 and 0; 0.006 | 0 and 0; 0.005 |
| 12.5% | 13 and 2; 0.43 | 0 and 0; 0.007 | 15 and 13; 0.97 | 0 and 0; 0.013 | 0 and 0; 0.009 | 0 and 0; 0.007 |
| 15% | 15 and 12; 1.08 | 0 and 0; 0.012 | 20 and 18; 2.33 | 1 and 0; 0.054 | 0 and 0; 0.016 | 0 and 0; 0.019 |
| 20% | 25 and 23; 4.30 | 4 and 0; 0.14 | 29 and 24; 6.68 | 18 and 5; 5.76 | 10 and 1; 0.32 | 3 and 0; 0.15 |

With a 5,000-row half-life over 20,000 rows, refitting cut captured streams at 15% and 20% outliers from 15 and 26 of 40 down to 0 and 2. Over 20,000 rows, a 200-row refit left the same 4 streams at 20% as 500 rows (worst 0.18). Over 2,000 rows at 20%, the default 500-row refit left 10 streams past 0.05, compared with 18 for 200 rows and 3 for 1,000 rows.

**At 20% overall contamination, one-sided outliers reach 40% on the `x > 0` half — near Huber's breakdown edge.** Because the batch refit initializes weights from the already-pulled one-pass fit, heavy one-sided clusters can occasionally still pull it. Over 20,000 rows, a 1,000-row refit reduced streams past 0.05 to 2 of 40 (none past 0.25).

**Refitting similarly protects `sgd(loss="huber")`.** Without a refit, starting from zero slopes left 29 of 40 streams captured at 20% outliers over 2,000 rows (worst 3.9) and 3 at 10% (worst 0.070). Over 20,000 rows at 20%, 31 streams ended captured (worst 1.6). With refitting enabled (counts past 0.05 and 0.25 from `RLM`, plus worst gap):

| outliers | 20,000 rows, 500 (default) | 2,000 rows, 200 | 2,000 rows, 500 | 2,000 rows, 1,000 |
|---|---|---|---|---|
| 5% | 8 and 0 of 40; worst 0.091 | 5 and 0; 0.065 | 5 and 0; 0.065 | 5 and 0; 0.065 |
| 10% | 9 and 0; 0.11 | 2 and 0; 0.075 | 2 and 0; 0.075 | 2 and 0; 0.076 |
| 12.5% | 11 and 0; 0.11 | 7 and 0; 0.098 | 7 and 0; 0.097 | 7 and 0; 0.097 |
| 15% | 12 and 0; 0.13 | 10 and 0; 0.076 | 8 and 0; 0.078 | 11 and 0; 0.079 |
| 20% | 24 and 0; 0.16 | 16 and 3; 2.99 | 8 and 0; 0.14 | 8 and 0; 0.13 |

Apart from the 200-row refit at 20% contamination, slopes sitting past 0.05 reflect the stochastic wander of a constant learning rate (median distance ~0.03 across every contamination level).

**`quantile`'s refit tightens worst-case accuracy sharply toward batch `QuantReg`.** Measured across 50 undecayed 8,000-row streams of $`y = 1 + 2x_0 - x_1 + 0.5\,\varepsilon`$ (with standard Laplace noise $`\varepsilon`$), the table reports the worst-stream maximum coefficient error against statsmodels' `QuantReg`:

| contamination in first 500 rows | `quantile_refit_rows=0` | 500 (default) |
|---|---|---|
| clean | 0.015 | 0.013 |
| 20% wild (+50 where $x_0 > 0$) | 0.057 | 0.029 |
| first three rows off by `1e4` | 0.52 | 0.013 |
| t(2) noise | 0.013 | 0.014 |
| Cauchy noise | 0.023 | 0.014 |
| level shift of 20 | 0.29 | 0.29 |

A standard error of a coefficient is 0.0056 here, and the median stream of the clean rows is 0.0023 off with the refit. The worst streams are those whose residuals say the fit is off its level: the prediction then adds a share of their quantile ([`quantile`](../models/regression.md#quantile--robust-regression)), and the intercept that `coef` reports moves with it, by up to about two standard errors.

When *all* 500 opening rows share a level shift of 20, they look internally consistent rather than outlying. The refit therefore keeps them until later rows outweigh them, making an early level shift the worst case in that table. Likewise, loading a saved state onto a stream at a new level does not re-run the refit, so old rows fade only as new data accumulates.

**Memory for refit buffers stays strictly bounded.** Each target buffers rows until its refit triggers (short [groups](../GLOSSARY.md#the-model-bank-and-what-it-reads) that never hit the threshold retain their rows until end of stream). Null-target rows that only age the [clock](../GLOSSARY.md#time) compress into runs of equal clock steps. If a target exceeds 4 runs per buffered row, it aborts the refit and keeps its one-pass fit — which never happens on regular clocks because any gap compresses into one run. Across all groups of a [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads), `refit_budget` caps total reserved refit memory at 320 MiB by default ([`huber`](../models/regression.md#huber--robust-regression)).

## A level shift: the trade-off a robust scale makes

**A robust scale slows adaptation immediately after a genuine level shift.** Online, a burst of large residuals looks identical on any single row to a permanent jump in level. Until the MAD itself crosses over to the larger residuals, Huber down-weights every post-shift row as if it were an outlier. Setting `huber_scale_half_life` (defaulting to the model's `half_life`) decouples scale memory from fit memory: a shorter scale half-life tracks shifts faster, while tolerating shorter outlier bursts.

The benchmark tests $y = 2x + 0.5\varepsilon$ with standard-normal $x$ and $\varepsilon$ (seed 1, 14,000 rows, fit half-life 500, and a +20 jump at row 10,000). It reports mean absolute error after the shift:

| model and scale | rows 0–200 after shift | rows 200–400 after shift |
|---|---:|---:|
| least squares (`huber_delta=inf`) | 17.6 | 13.3 |
| `"rms"` | 19.0 | 15.1 |
| `"mad"`, scale half-life = fit's 500 rows | 19.9 | 19.5 |
| `"mad"`, `huber_scale_half_life=100` | 19.2 | 14.6 |

In all four rows, the fit's 500-row half-life governs full convergence (~2,000 rows). During the first 400 rows, however, MAD at the full 500-row memory stalls adaptation (`19.5` vs. `13.3` for least squares over rows 200–400) because each shifted row enters at weight $1.345 \cdot 0.5 / 20 \approx 0.03$ until the median crosses over. The lag hits `sgd(loss="huber")` even harder because gradient clipping caps each step at `learning_rate · huber_delta` times the scale. Over rows 200–400 after the shift, its MAE was `17.33` under 500-row MAD, `2.45` under `"rms"`, and `2.99` with `huber_scale_half_life=100`. Use break diagnostics ([DIAGNOSTICS.md](../DIAGNOSTICS.md#has-it-broken)) to detect level shifts directly.

## What a robust scale cannot protect against

**Because Huber weights depend solely on residuals, they do not protect against high-leverage feature outliers.** An observation far out in feature space pulls the regression line toward itself, keeping its own residual small and retaining full weight. Concentrated outliers in one region of `x` behave the same way once they become a local majority. At 30% overall contamination (60% of rows with `x > 0`), the MAD breaks down alongside every residual-only estimator. Resisting leverage outliers requires either per-row leverage diagnostics (available from solves like `ewridge`) or multi-pass robust estimators, which a streaming engine has only inside the opening refit window.
