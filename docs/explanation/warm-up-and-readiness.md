<!-- kind: explanation -->
# Warm-up and readiness

When a streaming model starts from zero history, its first predictions rest on too few rows to be trustworthy. This guide explains how rheon's readiness gates withhold early predictions, why `min_weight` and `min_settled_frac` behave differently when arrival rates shift, how the noise gate works, and how clustering and regime models seed themselves.

**Every model learns starting from row 1, yet reports predictions only once readiness checks pass.** A model learns every row it does not [skip](../GLOSSARY.md#the-model-bank-and-what-it-reads) (rows with null features or weights). Rows with a null target still emit predictions without updating that target (except `rls`, which requires all targets to be non-null to learn). A [gate](../GLOSSARY.md#warm-up-and-readiness) on a [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) — such as `min_weight` — holds predictions back until its condition is met. On any [withheld](../GLOSSARY.md#warm-up-and-readiness) row, the prediction is null and `withheld_reason` names either the blocking gate or a numerical/identification issue:

| non-gate `withheld_reason` | when it fires |
|---|---|
| `ill_conditioned` | an `ewridge`, `huber`, `quantile`, or `expectile` solve is too close to singular to give the fit its loss defines: distinct features are nearly dependent, and the target depends on what the running sums lose (an exact duplicate or sum is served, and counted in `solve_failures`), or a `gmm` covariance fails Cholesky factorization (which also resets the model to re-seed) |
| `unstable_rate` | an `sgd` learning rate exceeds its stability bound |
| `not_identified` | a `garch` start cannot yet distinguish time-varying variance from constant variance, a `quantile` target has too few rows for its least-squares warm-up to predict to within the noise, or a `multinomial` or `ordinal` row's probabilities are too uncertain ([below](#the-classifiers-gate-what-a-rows-probabilities-are-expected-to-cost)) |
| `scale_ratio_moved` | a `corrchange` span where the two columns' scale ratio shifted |
| `level_beyond_sample` | a `tdigest` or `ddsketch` quantile query past what observed rows identify |
| `not_converged` | a `gmm` start whose fit still moves across initialization tries |
| `above_max_state_bytes` | a `gmm` buffer hits its memory cap before completing initialization |

See [Is it ready?](../DIAGNOSTICS.md#is-it-ready) for the full precedence order of all reasons, and [Decide when a model is ready](../how-to/decide-when-a-model-is-ready.md) for a side-by-side recipe running the three main gates.

**Gates withhold output only — they never pause learning.** During [warm-up](../GLOSSARY.md#warm-up-and-readiness) (rows before a model becomes [ready](../GLOSSARY.md#warm-up-and-readiness)), every valid row still updates model state normally. Three internal residual trackers also fold residuals from gate-withheld rows: `sigma` (and `zscore`), the drift detector's scale (`emit_drift`), and online grid ranking (`emit_selected` and `emit_averaged`). Online ranking evaluates every [grid point](../GLOSSARY.md#grids) by recent error. A row the model itself refuses, as `not_identified`, has no prediction and so no residual: none of the three folds it. See [Warm-up gates](../MODELS.md#warm-up-gates) for defaults and fields per model.

## Three questions, one gate each

Readiness splits into up to three distinct questions, each backed by its own metric and gate. Every decaying model answers the first two, and the four models tracking estimation variance (`ewridge`, `rls`, `kalman`, and `lasso`) answer the third as well:

| question | metric | gate |
|---|---|---|
| has enough row weight accumulated? | `weight_sum` (decayed prior weight), or Kish's effective size of it under the default floor | `min_weight` |
| how close is the decayed model to steady state? | `settled_frac` (clock-based fraction of steady-state weight) | `min_settled_frac` |
| would estimation variance overwhelm the prediction? | `error_inflation` (total prediction error over pure noise) | `max_error_inflation` |

Models that initialize starting values from opening rows add a fourth gate, `warm_rows` ([Seeding](#seeding-a-model-that-places-its-starting-values)). A fifth diagnostic — how much of each coefficient comes from data rather than ridge shrinkage — is reported without gating ([Identification: a report with no gate](#identification-a-report-with-no-gate)).

**These gates open on very different timescales, which is why each has its own metric.** Consider four features with `half_life=50`, a tiny ridge, and one row per clock unit. The noise gate (`max_error_inflation`) opens around row 13, once Kish's size of the rows behind it reaches 11, where a fresh row's estimation variance falls to the noise's for five coefficients (four slopes plus intercept), when `settled_frac` is only about 0.15. By contrast, `settled_frac` reaches 0.5 at `t = 51` and 0.99 near `t = 333`. Under constant arrival rates, `weight_sum` equals `settled_frac` times its ceiling; when arrival rates change, the two diverge ([Why `min_weight` is hard to set](#why-min_weight-is-hard-to-set)).

## `weight_sum`: the weight behind a prediction

**`weight_sum` measures the exact prior row weight backing the current row's prediction.** It is read *before* applying the current row's [decay](../GLOSSARY.md#time) and before learning that row, so it starts at 0 on row 1 and after every [reset](../GLOSSARY.md#time). With unit weights and no decay, `weight_sum` trails the row count by 1. Under exponential decay, prior weights shrink by half every [half-life](../GLOSSARY.md#time) along the [clock](../GLOSSARY.md#time), so `weight_sum` plateaus at a ceiling where each new row replaces what decay removes. For unit-weight rows spaced $d$ clock units apart under half-life $H$, each step scales weight by $q = 2^{-d/H}$, giving ceiling $W_\infty = 1 / (1 - q)$. At $H = 50$, that ceiling is 72.6 when $d = 1$ and 14.9 when $d = 5$; at $H = 600$ and $d = 0.1$, it reaches ~8,657.

**`weight_sum` shares one uniform definition across every model, so one `min_weight` behaves consistently across a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads).** Every model records it pre-decay and pre-update, counting only active weight inside any hard window (`window_size`). Multi-target regressions check `min_weight` per target using rows where that target is non-null, so sparse targets warm up later than dense ones. By contrast, `rls` learns only when all targets are present and checks its shared learned weight.

**`weight_sum` is total weight rather than effective sample size.** A row weighted 10 adds ten times as much to `weight_sum` as a row weighted 1, and exponential decay concentrates weight on the newest rows. Kish's effective sample size, $n_{\text{kish}} = (\sum_i w_i)^2 / \sum_i w_i^2$, measures how many equally weighted observations carry equivalent variance. Under steady unit-weight decay, `n_kish` stabilizes near twice `weight_sum`, whereas one huge-weight row collapses `n_kish` toward 1. Models storing a [Gram](../GLOSSARY.md#fitting-a-model) (such as `ewridge`) expose `n_kish` alongside `weight_sum` in `bank.gram()`, and `quantile`'s warm-up reads Kish's size of raw weights directly.

**`quantile` starts on least squares, and serves a quantile meanwhile.** Its Newton steps need a band of rows near the quantile: about two rows a coefficient at the median, and more at a tail level, where few targets lie near the quantile. Until its rows carry one they are least-squares rows, whose fit is the conditional mean, and the prediction adds the weighted quantile of its rows' residuals. While the refit's rows are held (`quantile_refit_rows`, 500 by default) those are read exactly, at the fit as it stands. With `quantile_refit_rows=0` no row is held, and the residuals are the ones the first fits, on barely a row a coefficient, scored: the first predictions are worse for it, so keep the refit where the first rows matter. It is withheld as `not_identified` until the least-squares fit is known to within the noise, about two rows a coefficient by Kish's size of the decayed weights. That size levels off near 2.9 half-lives of rows, so a half-life under about 0.71 rows a coefficient never serves, and the bank raises a `ReadinessWarning` that names the half-life to pass. A somewhat longer one serves for good from least-squares rows and their level, which gives the asked share of targets on average over rows. [The update](../models/regression.md#quantile--robust-regression) has the formulas and the measured coverage.

**Default `min_weight` matches the minimum rows needed to identify each model.** Every linear model except `ewridge`, `kalman` and `holt` defaults `min_weight` to one row per parameter (features plus intercept if enabled). Covariance and clustering models (`ew_cov`, `ew_class`, `kmeans`, `micro`) default to feature count plus one, and feature-free `holt` defaults to 1. `ewridge` leaves `min_weight=0` because its noise gate (`max_error_inflation`, enabled by default) already withholds under-determined rows. `kalman` leaves it at 0 under its own noise gate, because its weight fades at the noise estimate's `half_life` and not at `coef_half_life`; with that gate off it takes one row per parameter. `rls` keeps the floor beside its gate, which stays open once passed ([The noise gate](#the-noise-gate-estimation-error-against-the-noise); [Warm-up gates](../MODELS.md#warm-up-gates)).

**The default `min_weight` counts rows, so it reads Kish's effective size rather than `weight_sum`.** One row per parameter says how many observations the fit rests on, and `weight_sum` is not a count. Rows of weight `0.01` reach a `weight_sum` of 5 only after 500 rows. Rows of weight 100 pass it once a single row is learned, which identifies nothing. Kish's size of the same rows, $(\sum_i w_i)^2 / \sum_i w_i^2$, is read under the same decay and inside the same window. Multiplying every weight by a constant does not move it, so it moves no `min_weight` gate. Nor does it move `glm`'s identification gate, which reads the fit's standard error with the weights taken at their own mean, $\sum w^2 / \sum w$, and counts its `ridge` in pseudo-rows of that mean size. With unit weights and no decay it is exactly the row count, so there the gate opens on the row it always did. With unit weights under decay, every older row weighs less than 1, so Kish's size is at least `weight_sum`, and the default floor opens on the same row or earlier. `quantile` opens on the same row: its size is the smaller of Kish's and the decayed count, here the weight. A gap in the clock scales every row's weight alike, so it leaves Kish's size where it was: a fit that met the default floor before a gap still meets it on the first row after it. Once that row is learned the old rows' share is small, and the size falls toward 1 and builds again. With unit weights, a half-life of 50 and a floor of 6, a gap of 6 half-lives withholds 3 rows after it and one of 8 withholds 5, as the weight did. Under weights with a heavy tail, one row far heavier than the rest holds the size near 1 while it lasts, where the weight never withheld. At a floor of 6 and lognormal weights of `σ = 2`, that withholds 11% of rows at a half-life of 50 and 47% in a window of 40 (`σ = 1`: under 0.5%). Pass `min_weight` to read the weight instead. Each target is checked against its own rows' size, as `weight_sum` is checked per target. `weight_sum` keeps its meaning and is reported unchanged. A `min_weight` you pass is still compared with `weight_sum`, so a threshold set in weight units keeps working as it did.

## Why `min_weight` is hard to set

**A `min_weight` that opens quickly on a fast feed can become permanently unreachable on a slower feed.** Because the steady-state ceiling of `weight_sum` depends on the spacing between incoming rows, a spec cannot validate reachability upfront. By contrast, `min_settled_frac` reads the clock directly: a model reaches `0.5` after one half-life regardless of row spacing.

This example runs identical ridge specs under `min_settled_frac=0.5` and `min_weight=30.0` at two arrival spacings (`d = 1` and `d = 5`), capturing the `ReadinessWarning` emitted when `min_weight` exceeds the ceiling:

```python
import warnings

import numpy as np
import polars as pl
from rheon import polars as rp

# Generate y = 2x + noise at two clock spacings: every 1 unit and every 5 units.
rng = np.random.default_rng(2)
for step in (1.0, 5.0):
    t = np.arange(0.0, 1000.0, step)
    x = rng.standard_normal(len(t))
    frame = pl.DataFrame({"t": t, "x": x, "y": 2 * x + rng.standard_normal(len(t))})
    frame.write_parquet(f"every_{step:g}.parquet")

# Compare min_settled_frac=0.5 against min_weight=30.0 at half_life=50.
common = dict(targets=["y"], features=["x"], clock="t", gap_cap=10.0, half_life=50.0)  # gap_cap required with clock
specs = [
    rp.spec.ewridge("halfway", min_settled_frac=0.5, **common),  # open after one half-life on the clock
    rp.spec.ewridge("weighted", min_weight=30.0, **common),      # open once weight_sum hits 30
]
for step in (1.0, 5.0):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = pl.scan_parquet(f"every_{step:g}.parquet").rheon.fit_predict(specs).collect()
    # Report the first predicted row and its weight_sum for each gate.
    for spec in ("halfway", "weighted"):
        rows = out.select("t", pl.col(spec).struct.unnest()).filter(pl.col("pred_y").is_not_null())
        if rows.height == 0:
            print(f"a row every {step:g}, {spec}: never predicts")
            continue
        first = rows.row(0, named=True)
        print(f"a row every {step:g}, {spec}: first predicts at t = {first['t']:g}, weight_sum {first['weight_sum']:.1f}")
    # Print the recommended remedy sentence from any ReadinessWarning.
    for w in caught:
        if issubclass(w.category, rp.ReadinessWarning):
            print("  warning: " + str(w.message).split(". ")[-1])
```

```text
a row every 1, halfway: first predicts at t = 51, weight_sum 36.8
a row every 1, weighted: first predicts at t = 39, weight_sum 30.3
a row every 5, halfway: first predicts at t = 55, weight_sum 8.0
a row every 5, weighted: never predicts
  warning: Lower min_weight below 14.9, or increase half_life above 103, as https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md#is-it-ready explains.
```

At $d = 5$, `weight_sum` plateaus near 14.9, so `min_weight=30` withholds the entire stream forever. Meanwhile, `min_settled_frac=0.5` opens right after `t = 50` at both spacings (because `settled_frac`, like `weight_sum`, is evaluated pre-step, reaching 0.5 at `t = 51` when $d = 1$). The [readiness warning](../GLOSSARY.md#warm-up-and-readiness) (`ReadinessWarning`) computes the empirical ceiling and solves $H > -d / \log_2(1 - 1/N)$ (rounded up) to report the minimum `half_life` needed to reach $N = 30$.

**Readiness warnings wait until the model has had enough clock time to prove the gate is stuck.** A warning fires only after `settled_frac` reaches 0.95 (within 5% of steady state) and the gate still withholds every row for an extra half-life. Before that point, low `weight_sum` indicates a young stream. Each warning names the gate, spec, and target based on the rate seen so far — faster future rows or higher weights could still push weight past the ceiling ([Is it ready?](../DIAGNOSTICS.md#is-it-ready)).

## `settled_frac`: how near the steady state

**`settled_frac` tracks how close a decaying model is to steady state purely from elapsed clock time.** Over total decayed clock span $T$ since initialization or the latest reset (each step capped by `gap_cap`), `settled_frac` equals:

```math
\text{settled\_frac}(T) = 1 - 2^{-T / H}
```

It reaches 0.5 after one half-life $H$, 0.75 after two, and 0.875 after three at *any* row rate. At `half_life=50`, arrival spacings of 0.5, 1, and 5 yield ceilings of 144.8, 72.6, and 14.9 — yet identical `settled_frac` at every timestamp. Without decay, no steady state exists and `settled_frac` is null.

**`min_settled_frac` defaults to off because representativeness depends on the domain rather than internal statistics.** Forty rows sampled inside a single market regime can fit that regime cleanly yet miss the broader mixture a longer half-life was meant to average over. Enable `min_settled_frac` (for example `0.5` to require one full half-life of history) whenever your process cycles across regimes or seasons.

**Mean-form Gram models (`ewridge`, `lasso`) do not pull toward an arbitrary starting point.** Because they divide co-moments by accumulated weight, a 40-row stationary fit is just as unbiased as a 4,000-row fit (modulo ridge shrinkage) — only noisier, which `max_error_inflation` measures directly ([The noise gate](#the-noise-gate-estimation-error-against-the-noise)).

**Gradient models (`sgd`, `pa`, `ftrl`) do pull toward their initial zero weights while young.** Because their progress depends on step count and learning rate rather than clock span, `settled_frac` cannot measure their warm-up. Their default `min_weight` (one row per parameter) guards their earliest rows instead.

## The noise gate: estimation error against the noise

**`error_inflation` measures how much parameter-estimation uncertainty widens a prediction's error relative to pure noise, and `max_error_inflation` withholds rows while that ratio is too high.** Under constant-variance independent noise $\sigma^2$, any linear estimator's prediction variance at features $x$ has an exact closed form (with row decay $q_i$, row weight $w_i$, and ridge matrix $\Lambda$):

```math
\begin{aligned}
\mathop{\mathrm{Var}}\nolimits(\hat{y}(x)) &= \sigma^2 h(x), & h(x) &= x^\top G^{-1} G_2 G^{-1} x \\
G &= \sum_i q_i w_i x_i x_i^\top + \Lambda, & G_2 &= \sum_i q_i^2 w_i^2 x_i x_i^\top \\
\text{error\_inflation}(x) &= \sqrt{1 + h(x)}
\end{aligned}
```

Notice that $\sigma^2$ cancels completely from `error_inflation`, so no noise estimate is needed. Here $G$ is the model's sum-form Gram and $G_2$ is the same sum with squared decay and row weights. When feature spread stays stationary across the decay window, $G_2$ scales proportionally with $G$. That simplifies leverage to $h(x) = x^\top \hat{\Sigma}^{-1} x / n_{\text{kish}}$, where $\hat{\Sigma}$ is the ridged mean-form Gram. Averaged across the rows already in the fit, $h$ is $\text{edf} / n_{\text{kish}}$ — effective degrees of freedom divided by Kish's effective sample size.

An unseen row leans further because its features were not used to estimate $\hat{\Sigma}$. Under equal weights and Gaussian features, the mean of $1 + h$ over an unseen row equals $1 + p / (n - p - 1)$ (from the inverse Wishart distribution). At any Kish size, equal weights are the worst case: to second order $h = r + c r^2$ with $r = p / n$ and $c = 3 - 2 S_3 W / Q^2$, where $S_3 = \sum w^3$, $Q = \sum w^2$, and $S_3 W \ge Q^2$ by Cauchy-Schwarz. The gate therefore reads $\sqrt{1 + \text{edf} / (n_{\text{kish}} - \text{edf} - 1)}$, which bounds every weight profile and stays infinite until $n_{\text{kish}} > \text{edf} + 1$. At $p + 1$ equally weighted rows, the fit interpolates every seen row and the next row's error has infinite variance. By contrast, the in-sample form $\text{edf} / n_{\text{kish}}$ reads 0.33 where an unseen row's is 0.53 (ten coefficients, 30 rows) and 0.83 where it is 13.5 (12 rows). At the defaults with 10 features, the in-sample form served early rows at 7.5, 3.4, 1.9, and 1.4 times noise, while the bound serves its first row near $\sqrt{2}$. Pass `error_inflation_form="in_sample"` to keep the in-sample form. With a tiny ridge, $\text{edf}$ equals the parameter count (intercept included), so the gate automatically demands enough effective rows per coefficient.

**The default gate checks the average inflation $\sqrt{1 + \text{edf} / (n_{\text{kish}} - \text{edf} - 1)}$, adding zero per-row solve work.** Because $\text{edf}$ comes directly from each solve's factorization, checking it against `max_error_inflation` is nearly instantaneous.

**Enable `emit_error_inflation` to compute each individual row's exact leverage inflation.** Evaluating per-row $h(x)$ requires a triangular solve ($\approx k^2 / 2$ multiply-adds for $k$ coefficients), so rheon computes it only on request. Per-row inflation spikes sharply on out-of-distribution rows — for example, a row breaking a collinearity that held across all learned rows.

**Average inflation tracks realized error closely, while per-row inflation errs conservatively.** On a stationary stream with `n_kish` near 2.3× the parameter count, realized out-of-sample error stood at 1.214× pure noise while the gate's average read 1.197 (within 2%) and the mean per-row factor read 1.315. On short memories, per-row $h(x)$ overstates exact estimation variance by 10% at 12 effective rows per coefficient and 54% at 2.3. That happens because the recent rows dominating $G_2$ are the same rows the fit has already adapted to.

**Using Kish's effective sample size automatically adapts to unequal weights and feature count.** A single giant-weight row leaves `n_kish` near 1 regardless of how large `weight_sum` looks. Adding features increases $\text{edf}$, automatically holding predictions back longer without manual retuning.

**`ewridge`'s default `max_error_inflation` ($\sqrt{2}$) withholds predictions whenever a fresh row's estimation variance equals or exceeds noise variance.** Under unit weights before heavy decay that is until Kish's size reaches $2p + 1$ for $p$ coefficients, and in general $p + 1 + p / (g^2 - 1)$ at a gate $g$. Its first solve waits for Kish's size to reach one row per coefficient, a count whatever the weights' scale. `ar`, `vector_ar` and `hawkes` read the same gate, on by default. `rls` and a linear-Gaussian `kalman` read the same ratio only at the start (below). `lasso` also supports `max_error_inflation` (off by default) and sets $\text{edf}$ to its active coefficient count.

**Under a prior, `ewridge`'s gate measures estimation variance alone, and takes the prior to be worth its weight.** With a `coef_prior` column or a `prior_from` parent, $\text{edf}$ counts only what the rows settle, and the ratio is $\sqrt{1 + \text{edf} / n_{\text{kish}}}$. A group with no rows yet reads 1 and is served from the prior, where the prior covers the intercept too (`prior_include_intercept`). The parent's own estimation variance is not in the ratio either. The parent's gate answers for it: a parent hands its coefficients down only while its own gates would let it predict, and until then the child has no prior. A fit solved with no prior, for that reason or for a null in the column, is judged by the ratio the same spec alone reads. Under a `window_size` the spec alone also withholds a row far from those it holds, a rule a spec under a prior does not have. The gate cannot see whether the prior is right: a prior far from a group's true coefficients biases the fit, and that bias is not in the ratio. Lower `prior_weight` where groups differ much from their parent. Slope bounds change nothing here, since the gate reads the fit without them.

**`rls` and `kalman` read the ratio at the start of the fit, and stay open once it is met.** Their gate counts the rows learned since the fit started, $N$, without aging them, and opens at the first row where $\sqrt{1 + e / (N - e - 1)}$ is under the limit, $e$ the coefficients those rows have determined. Read at the fit's own memory instead, the ratio of a short memory is a constant that no further row changes. Kish's size of a memory of $h$ rows tends to $(1 + \lambda)/(1 - \lambda)$, $\lambda = 2^{-1/h}$: 14.5 at $h = 5$, which no fit of more than 6 coefficients passes, so a ten-feature filter at `coef_half_life=5` would be withheld for good. Its long-run error is about the noise's own variance on coefficients that do not move, and on coefficients that do, the short memory is what follows them. So the gate withholds what more rows cure, the first rows after a start, and leaves the length of the memory to you. `rls`'s `min_weight` floor still asks Kish's size of the held weight for one row per coefficient, so it at `half_life=5` with 15 or more coefficients is withheld until you lower `min_weight`.

**The gate removes the worst rows of a start.** With the `min_weight` floor alone, the first ten rows served read an estimation error of 1.5 to 5.5 times the noise's variance. With the gate they read 0.64 to 1.75 times. That is on 300 simulated streams each of 10 and 20 features, coefficients that do not move, and half-lives from 2 rows to unlimited. After the gate has opened, `error_inflation` in `bank.summary()` reports what the memory itself costs: $\sqrt{1 + k / n_{\text{kish}}}$ on `rls`, and the per-row form's average over the features on `kalman`. It can sit above `max_error_inflation` on a fast fit that is served.

**A row counts toward $N$ for its share of the usual weight, and once at most.** It adds $\min(1, w / \bar w)$, $\bar w$ the decayed mean weight with the row in it. At equal weights that is the count of rows. Kish's size of the whole history would let one early heavy row hold the gate shut: a first row of weight 100 followed by rows of weight 1 keeps it under 23 until row 390. A row far heavier than the rest fixes about one direction of the coefficients, so it counts for one row. A constant factor on every weight moves nothing.

**Rows much lighter than those after them stop counting.** $N$ judges each row by the mean weight of its own time, so 15 rows of weight $10^{-6}$ would still count 15 once rows of weight 1 have made them worthless. The gate therefore reads the smaller of $N$ and $\sum \min(w_j, \bar w_j) / \bar w$, the same capped weights at the mean weight now. The two agree at equal weights, and the first is the smaller when weights fall.

**The gate reads the rows the fit holds instead where they are worth more.** Kish's size of the held rows at their decayed weights, $s_1^2 / s_2$, is what the estimate is made with, so the gate reads the larger of it and the count. At equal weights that is the count. It matters where weights drift, since each row then counts for less than one. Weights that grow without end are the limit of this. Growth of a share $g$ a row holds the count at about $1/g$ for good and Kish's size at $(2 + g)/g$, less under a decay. So the default gate opens at growth up to about $1/e$ a row with no decay, 9% at ten features, and up to 5% at `half_life=20`. The count carries a shorter memory to about $1/(2e + 1)$, 4%. Past that nothing is served at the default. A higher `max_error_inflation` reaches further, `2.0` to about 13% a row on that undecayed fit, and past about 18% only `inf` serves it. Weights that do not grow without end avoid the limit.

**A merged fit is open where any of its parts is.** Shards of an undecayed `rls` merge into one fit. The rows of an open shard have already pinned the coefficients, and the other shards' rows only add to them.

**A long gap does not close the gate; on `rls` the `min_weight` floor is what remains.** After a gap of many half-lives `rls` keeps a quarter row a coefficient of its old rows, which holds the coefficients while the new rows come in ([Gaps, sessions and steps back](time-and-decay.md#gaps-sessions-and-steps-back)). The floor withholds the rows where Kish's size of the old rows and the new together is under one row per coefficient: the third to the fifth row after a gap of 20 half-lives on ten features, the third to the twelfth on twenty. Where the truth has not moved, each row served there reads at most about the noise's variance (300 groups). Fitted to the new rows alone, the first row the floor lets through would read 14 to 19 times it. Where the truth has moved, the first rows served carry part of that move, and the default gate and floor say nothing of it: set `session_gap="reset"`, or a higher `min_weight`, where a gap means a new regime. `kalman` returns to its prior around the old coefficients instead, and at the default `p0` no row after the same gap read over 2 times.

**`kalman`'s gate credits its prior for what it is worth.** A prior is information, and precisions add: if $V_{\text{prior}}$ is the prior's own estimation variance at an average row and $V_{\text{rows}} = k / (N - k - 1)$ the rows', a fresh row's estimation variance $V$ obeys $1/V \ge 1/V_{\text{prior}} + 1/V_{\text{rows}}$. The trace of a parallel sum is at most the parallel sum of the traces, and the mean over the design goes inside by Jensen's inequality. The same formula read at $e = k n/(n + m)$, $m$ the prior's worth in rows, is at or above that bound at every $n$ and $m$, so $e$ counts the coefficients the rows have determined. On standardized features the rows' information on a slope is their weight $s_1$, and its share of the posterior's is at most $s_1 P_{ii}$, $P_{ii}$ the slope's posterior variance in units of the noise, so each slope counts $\min(1, s_1 P_{ii})$. The intercept counts 1, its prior diffuse, and so does a slope whose feature has no usable scale yet. Without `standardize` the features' scales are not in the state and $e = k_{\text{total}}$. With no forgetting a slope counts $n/(n + 1/p_0)$ or more, so `p0` is $1/p_0$ rows a slope. On 5 to 10 features of a truth drawn from that prior, `p0 = 0.01` was served from the fourth row at the earliest and on average 7 to 11 rows before the count. The rows it added read an error of 0.29 to 0.34 times the noise. The default `p0 = 1` moved no row on the same streams, as the rows' own spread around their mean is under $s_1$. The credit holds given the prior: a prior three of its own standard deviations off the truth was served on rows reading twice the noise (`p0 = 0.1`), as a confident ridge penalty that is wrong would be.

**`kalman` also has an exact per-row form, `error_inflation_form="per_row"`.** It reads $\sqrt{1 + z^\top P^- z / R}$ at each row, the prior predictive variance its `predict` step gives (coefficient covariance $P^-$ over noise $R$), which `emit_error_inflation` writes whichever form gates. That variance counts the coefficients' drift over the step as well as the estimate's sampling error: In the long run its mean is $k p \cdot \bar n / (\bar n - k - 1)$, with $p = 2^{d/h} - 1$ and $\bar n = (1 + \lambda)/(1 - \lambda)$. That is about twice `rls`'s ratio on the same fit, so a threshold does not carry from one model to the other: at $\sqrt{2}$ it withheld up to 60% of the long-run rows whose realized error was under the noise. A `max_error_inflation` you pass is read on whichever form `error_inflation_form` names, the bound by default, as on every other model. Nonlinear models (`huber`, `quantile`) and gradient models (`sgd`) reject `max_error_inflation` and rely on `min_weight` and `min_settled_frac` instead.

## The classifiers' gate: what a row's probabilities are expected to cost

**`multinomial` and `ordinal` judge each row by the log loss its probabilities are expected to add.** Their fit has a covariance, so at every row the gate can read how uncertain each pair of classes' log-odds is, and how much that uncertainty matters to the probabilities there. A row is served where the expected excess, in nats, is at most `max_se**2 / 8`: what two classes at even odds lose when their log-odds have a standard error of `max_se`. The fitted probabilities cannot weigh their own error, because a thin fit is overconfident exactly where its error is largest. So the gate weighs each pair one standard error nearer to even odds. The part of the uncertainty that is a class's level is weighed at most at the classes' shares of the stream, because its count places it: a class known to be rare then does not shut the gate, though its log-odds are uncertain. The part that is the slopes' is not, because a row far out along them can be one where the rare class is likely. Its `coef` does wait for that class: a row can carry probabilities and no `coef`.

**`se_gate` says whether uncertain log-odds alone withhold a row.** Under the default, `"link"`, the same sum with each class at its share of the stream must be within the limit too, so a row the features place sharply is withheld while its log-odds are unsure. `"probability"` serves it, and serves many such rows wrongly for about one half-life after a signal dies. It also serves a few percent of rows far out along a direction the learned rows barely place, confidently and at whole nats. Neither setting sees a change of regime: a class's first rows, or a signal that has just died, are predicted by the fit of the rows before them. The reading is low in one place under the default too: a row where a rare class is likely, while the fit has not yet seen its slope, can be served at about twice the limit. [`multinomial`'s entry](../models/clustering.md#multinomial--softmax-logistic-regression) has the equations, the sizes, and how many rows a rare class costs under a short half-life.

## Identification: a report with no gate

**`support_coef` reports how much of each slope comes from data versus the ridge penalty.** Emitted alongside `coef` by `ewridge`, `huber`, and `quantile`, it reads the diagonal of the ridge smoother matrix formed from the unpenalized mean-form Gram $S$ and ridge penalty $\lambda$:

```math
\text{support\_coef}_j = \bigl[S (S + \lambda I)^{-1}\bigr]_{jj} \in [0, 1], \qquad \text{edf} = 1 + \sum_j \text{support\_coef}_j
```

`huber` and `quantile` at their default ridge refine the solve, so that the ridge holds back its shrinkage's square. Their share is $`1 - \lambda^2 [(S + \lambda I)^{-2}]_{jj}`$, never below the one above.

Two identical features score `0.5` each, and a frozen feature decays smoothly toward `0` as its spread fades. The intercept has no data share, and summing all slope shares (plus 1 when an intercept is present) equals $\text{edf}$ — breaking the noise gate down parameter by parameter.

**Low identification triggers a one-time warning rather than withholding predictions.** Collinear models still predict accurately whenever the collinearity persists. On a stream with 0.100 noise spread, duplicating one feature left ordinary prediction error at 0.104 (matching a clean fit) even though true slopes `(1, 3)` split as `(2, 2)`. Error spiked to 1.022 only on rows where the duplicate diverged from its twin — exactly what per-row `error_inflation` catches. A one-time warning therefore fires (without gating) if the ridge outweighs data on any slope. That warning waits until all gates open and the stream reaches 95% of steady state (`settled_frac >= 0.95`), avoiding false alarms from noisy early spreads.

## Seeding: a model that places its starting values

**Models requiring initialization buffer their first `warm_rows` rows, fit starting parameters, and replay those rows.** `kmeans` places initial centers, `hmm` initializes hidden states, and `bocpd` calibrates its prior when none is supplied. Before seeding completes, predictions are withheld — first as `below_min_weight` (unless `min_settled_frac` blocks first) until `min_weight` passes, then as `below_warm_rows`. Once seeded, the model replays the buffered rows and frees the buffer, returning memory to fixed state size. (`kalman` accepts no `warm_rows` parameter, yet emits `below_warm_rows` per target until an initial row sizes that target's prior.)

**`kmeans` defaults to the best of ten Lloyd-converged greedy k-means++ starts so one bad start never merges two clusters permanently.** If a single center claims two nearby clusters, both sit inside its radius — hiding them from the `split_merge` move, which acts only on distant outliers. Plain k-means++ draws centers proportional to squared distance, whereas scikit-learn's greedy variant (`init="k-means++"`) samples multiple candidates per center and keeps the tightest one. On five 4D clusters, a single greedy start run to convergence still ended in a partition 1.87× worse than optimal in 9 of 100 seeds (28 of 100 for plain k-means++). The default `init="lloyd"` therefore runs Lloyd's algorithm to convergence from ten greedy k-means++ starts and picks the lowest-objective partition.

**On Fränti and Sieranoja's clustering benchmarks, ten greedy starts drastically cut missed clusters — eliminating misses completely on S1 and S2.** Each dataset ran in 50 random stream orders. S1 and S2 hold 15 clusters, while A1, A2, and A3 hold 20, 35, and 50 clusters (leaving only 10 to 25 rows per cluster inside the 500-row buffer). Plain starts (ten Lloyd runs from ten plain k-means++ starts) left A-set medians 1.26× to 1.35× above optimal:

| dataset | orders missing a cluster (default) | orders missing a cluster (plain starts) | median objective / optimum (default) |
|---|---:|---:|---:|
| S1 | 0 of 50 | 10 of 50 | 1.001 |
| S2 | 0 of 50 | 13 of 50 | 1.001 |
| A1 | 10 of 50 | 39 of 50 | 1.009 |
| A2 | 30 of 50 | 50 of 50 | 1.101 |
| A3 | 44 of 50 | 50 of 50 | 1.104 |

**Seeding runs once per group at its `warm_rows`-th row, so banks with thousands of wide groups incur that startup time per group.** At the slowest default measurement (91 ms for 400 features), 10,000 groups can spend up to 15 minutes seeding in total. Benchmarked at default `warm_rows=500` and `n_clusters=8` on an Apple M4 Pro (single-threaded ten-start runs under heavier load versus 200-run / 40-run single-start medians, so compare roughly):

| seeding method | features | cluster layout | time | machine load average |
|---|---:|---|---:|---:|
| `"lloyd"` (default) | 400 | separated (converges in a few passes) | 56 ms | ~110 |
| `"lloyd"` (default) | 400 | overlapping | 91 ms | ~110 |
| `"lloyd"` (default) | 20 | — | 1.9 ms | ~110 |
| `"k-means++"` (4 candidates/center, placement only) | 400 | — | 2.8 ms | < 15 |
| `"k-means++"` (placement + replaying 500 rows) | 400 | — | 3.9 ms | < 15 |
| plain k-means++ (1 candidate/center, placement only) | 400 | — | 0.8 ms | < 15 |
