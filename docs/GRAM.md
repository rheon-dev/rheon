<!-- kind: explanation -->
# Wide fits from Grams

One streaming pass over a large dataset can leave a compact *Gram* for each time block. Downstream ridge grids, lasso paths, collinearity diagnostics, and stability selection then run directly on those Grams without ever re-reading the raw rows.

Every weighted least-squares fit depends on its input rows only through a small set of sufficient statistics. Those sums are the total weight, feature means, centered feature co-moments, and each target's mean, variance, and centered cross-moments with the features. Together, they form the fit's *Gram*. Three rheon models — `ewridge`, `lasso`, and `ew_cov` — maintain a Gram inside their state, and `bank.gram()` exports it as NumPy arrays in a dictionary typed as `rheon.gram.Gram`. Because a Gram's size depends only on the number of columns and never on row count, one streaming pass over data far larger than memory leaves one compact Gram per week. Every downstream analysis in `rheon.gram` then operates directly on those Grams:

```text
  large stream (Parquet / Arrow)
    |
    v  one streaming pass (ewridge / lasso / ew_cov, group="week")
  weekly Grams (O(k^2) each, independent of row count)
    |
    +---> merge / subset   (pool any weeks, with or without fixed effects)
    +---> solve / stats    (ridge grids, constraints, box bounds, t-stats)
    +---> vif / condition  (collinearity diagnostics)
    +---> lars / lasso     (regularization paths & sign-flip stability)
```

Both `bank.gram()` and `rheon.gram` require NumPy, installed via `pip install "rheon[polars,numpy]"`. See the API reference for [`ModelBank.gram`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.gram) for every array key and exact algebraic identity.

Each workflow over saved Grams pairs a `rheon.gram` or `ModelBank` call with a runnable how-to guide:

| task | call | how-to |
|---|---|---|
| keep one Gram per week in a single pass | `rheon.spec.ewridge(..., group="week")`, `bank.gram()` | [Keep a Gram per block in one pass](how-to/fit-weekly-grams-in-one-pass.md) |
| pool selected weeks and score on held-out weeks | `rheon.gram.merge` | [Pool blocks, and score a fit on blocks held out](how-to/fit-weekly-grams-in-one-pass.md#pool-blocks-and-score-a-fit-on-blocks-held-out) |
| pool decayed weeks after aging to a common time | `rheon.gram.merge`, `bank.groups()` | [Age decayed blocks before you pool them](how-to/fit-weekly-grams-in-one-pass.md#age-decayed-blocks-before-you-pool-them) |
| pool weeks while removing block-level means | `rheon.gram.merge(..., within=True)` | [Pool within blocks to leave their levels out](how-to/fit-weekly-grams-in-one-pass.md#pool-within-blocks-to-leave-their-levels-out) |
| fit a ridge grid and compute standard errors and t-statistics | `rheon.gram.solve`, `rheon.gram.coef_stats` | [Fit a ridge from a Gram](how-to/fit-a-ridge-from-a-gram.md) |
| diagnose collinearity and fit on a column subset | `rheon.gram.condition`, `rheon.gram.vif`, `rheon.gram.correlation`, `rheon.gram.subset` | [Find the columns that leave a fit undetermined](how-to/fit-a-ridge-from-a-gram.md#find-the-columns-that-leave-a-fit-undetermined) |
| trace a lasso or elastic-net path | `rheon.gram.lars_path`, `rheon.gram.lasso_path` | [Choose columns on a Gram's lasso path](how-to/choose-columns-on-the-lasso-path.md#choose-columns-on-a-grams-lasso-path) |
| select features that hold stably across weeks | `rheon.gram.lars_paths`, `rheon.gram.solve_subsets(..., path=...)` | [Select columns that hold across the weeks](how-to/select-columns-stably-over-weeks.md) |
| calibrate stability thresholds via sign-flip null runs | `rheon.gram.solve_subsets(..., within=True, target_signs=...)` | [Set the threshold from null runs, by sign flips](how-to/select-columns-stably-over-weeks.md#set-the-threshold-from-null-runs-by-sign-flips) |
| re-screen features inside each half and null run | `rheon.gram.solve_subsets(..., jobs=...)` | [Screen the columns again for each half and each null run](how-to/select-columns-stably-over-weeks.md#screen-the-columns-again-for-each-half-and-each-null-run) |
| test whether coefficients persist week by week | `rheon.gram.solve_subsets` | [Fit each block alone, and read the spread](how-to/select-columns-stably-over-weeks.md#fit-each-block-alone-and-read-the-spread) |
| reload Grams from closed-group files, states, or NumPy | `rheon.gram.from_row`, `rp.ModelBank.load`, or numpy alone | [Read Grams from saved files](how-to/read-grams-from-saved-files.md) |
| cut Gram storage by half or three quarters | `bank.gram(dtype="float32", layout="packed")` | [Store a compact Gram](how-to/read-grams-from-saved-files.md#choose-a-compact-form) |
| accelerate wide Grams with row blocking and threads | `gram_block_rows`, `gram_threads` | [Fit hundreds of features](how-to/fit-hundreds-of-features.md) |
| fit Huber regression reusing one fixed Gram | `rheon.gram.solve`, two Polars queries per pass | [Run algorithm H over one Gram](how-to/fit-a-ridge-from-a-gram.md#run-algorithm-h-over-one-gram) |

Key terms used throughout Gram workflows:

| term | meaning |
|---|---|
| spec, bank | a spec defines one model, its input columns, and its clock policy. `rp.ModelBank` fits multiple specs together over the same stream |
| `ewridge`, `lasso`, `ew_cov` | the three models whose state maintains a Gram: ridge regression, lasso, and unsupervised moments ([MODELS.md's model table](MODELS.md#the-models-at-a-glance)) |
| Gram | the dictionary of centered moments returned per group by `bank.gram(spec)` (keys documented in `ModelBank.gram`) |
| column | one axis of a Gram: `"intercept"` first when the spec includes an intercept, followed by each feature |
| block | rows sharing one value of a spec's `group` column, along with that group's Gram (typically one week in the guides) |
| pool | combine Grams from disjoint row sets into a single Gram via `rheon.gram.merge` |
| clock, `gap_cap` | column measuring elapsed distance for `half_life`, `gap_cap`, and `solve_every` (such as `clock="ts"`, or row count when omitted). `gap_cap` caps single-step decay and is required whenever `clock` is set |
| `half_life` | clock distance over which row weights halve. Setting `float("inf")` weights all rows equally for plain least squares |
| `weight_sum`, `n_kish` | total decayed weight $W$ behind a Gram, and its Kish count $n_{\text{kish}} = W^2 / \sum_i w_i^2$ (equivalent count of unit-weight rows). Both equal row count under unit weights and `half_life=float("inf")` |
| active set, knot | along a lasso path, the nonzero-coefficient columns and any penalty where membership changes |
| half | a random half of the blocks (20 of 40 weeks in the guides), paired with its complementary 20-week half and pooled into one Gram |

In each dictionary returned by `bank.gram(spec)`, `weight_sum` holds total weight $W$, `means` holds the weighted feature means $m$, and `comoments` holds the centered $k \times k$ co-moment matrix $C$. For each target, `cross_centered` stores the centered cross-moment vector $c$ and `target_vars` stores the target variance $V$ (see [`ModelBank.gram`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.gram) for every key). Within-block pooling via `rheon.gram.merge(..., within=True)` adds `within_parts` (total non-empty blocks) and `target_within_parts` (non-empty blocks per target).

## How a Gram stands in for the rows

Two properties let a Gram replace raw rows completely. First, every least-squares objective is an exact function of the Gram. Second, storing moments in centered form preserves floating-point precision even when features sit far from zero. Every Gram reflects the rows learned by its spec at their decayed weights. Questions that depend on individual residuals or unrecorded columns still require scanning the stream.

### Every least-squares fit is a function of the Gram

**Any weighted sum of squared residuals depends on the data strictly through the Gram.** Take row weights $w_i$ summing to $W$, weighted feature means $m$, and centered feature co-moments $C = \frac{1}{W} \sum_i w_i (x_i - m)(x_i - m)^\top$. For a target $y$, take its weighted mean $\bar{y}$, variance $V$, and centered cross-moments $c = \frac{1}{W} \sum_i w_i (x_i - m)(y_i - \bar{y})$. For any intercept $b_0$ and slope vector $b$, the weighted mean squared residual expands exactly as:

```math
\frac{1}{W} \sum_i w_i (y_i - b_0 - x_i^\top b)^2 = V - 2 b^\top c + b^\top C b + (\bar{y} - b_0 - m^\top b)^2
```

No raw row appears on the right-hand side. Ordinary least squares minimizes this quadratic directly, ridge adds $\lambda b^\top b$, and lasso adds $\lambda \sum_j \lvert b_j \rvert$. Best-subset search, stepwise selection, and information criteria likewise compare its minimum across column subsets. Under a Gaussian linear model, this is Fisher's (1922) sufficiency: the Gram is a sufficient statistic for both the coefficients and the noise variance.

**Fitting on a subset of columns requires only extracting the corresponding sub-block.** Calling `rheon.gram.subset(g, ["intercept", "x0", "x5"])` slices those columns from $C$ and from every target's moment arrays, matching a dedicated pass over those columns alone. Include `"intercept"` unless you explicitly want a regression through the origin ([Find the columns that leave a fit undetermined](how-to/fit-a-ridge-from-a-gram.md#find-the-columns-that-leave-a-fit-undetermined)). Every solver in `rheon.gram` also accepts `features=`, which retains the intercept automatically and returns a full-width coefficient vector with `0` on excluded columns.

**The same identity evaluates out-of-sample MSE directly on held-out Grams.** Plugging a fitted $(b_0, b)$ into a held-out block's Gram gives the exact mean squared error across those held-out rows without reading them from disk. The only requirement is that target and feature moments cover the same rows, which always holds when the target has no missing entries ([Pool blocks, and score a fit on blocks held out](how-to/fit-weekly-grams-in-one-pass.md#pool-blocks-and-score-a-fit-on-blocks-held-out)).

**Centering preserves floating-point precision when columns have large offsets.** A raw second moment for a column near level $L$ stores $L^2$ plus its variance, so recovering variance via $\mathbb{E}[x^2] - m^2$ cancels leading digits. Because a float64 double holds about sixteen significant digits, a unit-variance column centered at `1e8` loses every digit of variance under raw sums. Rheon instead updates centered co-moments directly from running deviations via Welford's (1962) and West's (1979) weighted recursion, keeping target cross-moments centered at each target's own mean in `cross_centered` (Chan, Golub, and LeVeque 1983).

**`weight_sum` measures accumulated weight, while `n_kish` measures effective sample size.** Under `half_life=float("inf")` and unit row weights, both equal the row count. Under decay or unequal weights, $n_{\text{kish}} = W^2 / \sum_i w_i^2$ gives the equivalent number of equally weighted rows (Kish 1965), which standard-error calculations divide by.

### Which rows a Gram holds, and as of when

**A Gram reflects every row its model learned, weighted by the spec's decay schedule.** Under `half_life=float("inf")`, every row since the group began carries equal weight. Under a finite half-life, older rows decay progressively and any inter-row gap ages prior observations by at most `gap_cap`.

**With `window_size` set, a Gram covers only the active hard window.** All arrays — including target moments — reflect the hard window after the latest row, so `rheon.gram.solve` reproduces the exact hard-window regression.

**`bank.gram()` reflects the latest learned row, while `bank.coef()` reflects the latest solve.** Because models solve on the cadence set by `solve_every`, `bank.coef()` can lag `bank.gram()` between solves. Call `rheon.gram.solve` on the exported Gram whenever you need exact up-to-the-row coefficients.

### What a Gram cannot answer

Analyses that depend on individual residuals or unrecorded columns cannot be derived from a Gram alone:

| question | why a Gram cannot answer it | alternative |
|---|---|---|
| non-quadratic losses (robust, quantile, or logistic) | the optimum depends on each individual residual rather than quadratic moments | run `huber`, `quantile`, or `ftrl` over the stream; for Huber loss, iterate over the rows while reusing one fixed Gram ([Run algorithm H over one Gram](how-to/fit-a-ridge-from-a-gram.md#run-algorithm-h-over-one-gram)) |
| residual tails, autocorrelation, spread, and influential rows | requires inspecting per-row residuals | enable online spec diagnostics during the bank pass ([Is the model working?](DIAGNOSTICS.md)) |
| heteroskedasticity- or autocorrelation-robust standard errors | the sandwich middle matrix sums per-row $x x^\top e^2$ or lagged residual products | enable `emit_robust_se` on the stream ([Can its t be trusted?](DIAGNOSTICS.md#can-its-t-be-trusted)), or measure the dispersion of [per-block coefficients](how-to/select-columns-stably-over-weeks.md#fit-each-block-alone-and-read-the-spread) |
| unrecorded derived columns (squares, products, or lags) | their cross-moments were never accumulated during the pass | construct the column with Polars `with_columns` before the bank and re-run the pass |
| lagged co-moments spanning pooled block boundaries | each block records only pairs within its own rows | run `ew_cov(lags=...)` over the unsplit stream (`rheon.gram.merge` sets `lags` to `None`) |

## Pooling blocks

`rheon.gram.merge` combines Grams from disjoint row sets into one Gram, letting a single streaming pass support arbitrary subsets of blocks afterward. Input blocks must be disjoint: any row present in two blocks is double-counted because `rheon.gram.merge` cannot detect overlap. See [Pool blocks, and score a fit on blocks held out](how-to/fit-weekly-grams-in-one-pass.md#pool-blocks-and-score-a-fit-on-blocks-held-out) for runnable recipes covering union pooling, aging decayed blocks, and within-block pooling.

**Pooling uses Chan, Golub, and LeVeque's (1983) pairwise update so no large sums ever cancel.** Given two blocks $a$ and $b$ with weights $W_a$ and $W_b$, means $m_a$ and $m_b$, co-moments $C_a$ and $C_b$, and mean gap $\Delta = m_b - m_a$, the combined Gram is:

```math
\begin{aligned}
W &= W_a + W_b \\
m &= m_a + \frac{W_b}{W}\,\Delta \\
C &= \frac{W_a C_a + W_b C_b}{W} + \frac{W_a W_b}{W^2}\,\Delta\Delta^\top
\end{aligned}
```

Each target's moments merge analogously using `target_weights`. Every operation combines weighted moments and mean-difference outer products rather than subtracting large raw totals. Across forty weekly blocks in [Keep weekly Grams of hundreds of features](how-to/fit-weekly-grams-in-one-pass.md#keep-weekly-grams-of-hundreds-of-features), pooled Grams match full-data least squares within `1e-12`.

**To get the same bits from any number of workers, fix the blocks, not the workers.** Floating-point addition is not associative, so a pooled Gram's last bits depend on how the rows were split and on the order the parts are pooled in. The same parts pooled in the same order give the same bits. A different split of the same rows moves the last bits, by about as much as feeding one pass its rows in another order. So choose the finest partition you will ever need, such as one block per file or per day, and keep one Gram per block. Workers may then share the blocks out in any way. Pool all the blocks in one call, in one fixed order, such as sorted by block name. The result is then the same bytes whether one worker or a hundred built the blocks. Pooling already-pooled Grams instead rounds twice, so it is close to the one-call result but not promised to match it bit for bit.

**Decayed block weights are normalized to each block's own final row.** Under a finite half-life, an older week ended earlier than the stream's last row, so pooling it directly over-weights it by the elapsed decay since its end. Age each block to a common clock point before merging ([Age decayed blocks before you pool them](how-to/fit-weekly-grams-in-one-pass.md#age-decayed-blocks-before-you-pool-them)). Blocks fitted with `half_life=float("inf")` require no aging and pool directly.

**Setting `within=True` drops between-block mean shifts and pools only within-block variation.** Union pooling includes the between-block term $`\frac{W_a W_b}{W^2}\,\Delta\Delta^\top`$. Calling `rheon.gram.merge(blocks, within=True)` omits that term, averaging each block's centered moments directly by weight:

```math
\begin{aligned}
W &= \sum_i W_i, & C &= \frac{1}{W} \sum_i W_i C_i \\
T &= \sum_i T_i, & c &= \frac{1}{T} \sum_i T_i c_i, & V &= \frac{1}{T} \sum_i T_i V_i
\end{aligned}
```

Each target merges its weights $T_i$, centered cross-moments $c_i$, and variances $V_i$ across the blocks where it appeared (a block missing a target contributes to $C$ only). Whenever all blocks share identical means, union and within-block pooling produce identical co-moments and identical slopes.

**Within-block pooling corresponds to a fixed-effects regression with one intercept per block.** By the Frisch-Waugh-Lovell theorem (Frisch and Waugh 1933, Lovell 1963), regressing block-demeaned targets on block-demeaned features yields the exact slopes of a fixed-effects model with one dummy variable per block (Wooldridge 2010, chapter 10). Only co-movement inside each week drives the slopes, eliminating drifting weekly levels. Under `target_gaps="pairwise"`, a target with missing rows pools cross-moments over its observed rows while $C$ spans every row of the week ([Keep weekly Grams of hundreds of features](how-to/fit-weekly-grams-in-one-pass.md#keep-weekly-grams-of-hundreds-of-features)). Slopes can therefore differ slightly from row-filtered fixed effects, while targets observed on every row match exactly.

**Within-pooled fits omit a global intercept and subtract one degree of freedom per block.** The pooled Gram sets feature `means` to `0` (beside the intercept column's `1`) and discards individual block intercepts. It records non-empty block counts in `within_parts` and per-target counts in `target_within_parts`. `rheon.gram.coef_stats` reads `target_within_parts` as $B$ in $n - p - B$, where $n$ is `target_n_kish` and $p$ is the count of features with nonzero variance.

**Union pooling turns slow level drift into spurious significance.** Suppose both a slow feature (such as an EWMA with a week-long half-life) and a target wander independently across forty weeks. Their forty weekly means still correlate by roughly $\pm 1 / \sqrt{40} = \pm 0.16$ by pure chance. Union co-moments absorb that block-level correlation while standard errors divide by the full row count, treating forty weekly draws as thousands of independent confirmations. Within-block pooling removes that artifact cleanly ([Pool within blocks to leave their levels out](how-to/fit-weekly-grams-in-one-pass.md#pool-within-blocks-to-leave-their-levels-out)).

## A ridge and its t

`rheon.gram.solve` evaluates ridge regression across a grid of penalties in a single call, solving the exact same linear system as `ewridge`. `rheon.gram.coef_stats` computes residual variance, classical standard errors, and t-statistics from the Gram under standard least-squares assumptions. See [Fit a ridge from a Gram](how-to/fit-a-ridge-from-a-gram.md) for choosing a penalty on held-out weeks and inspecting its statistics.

**Ridge penalizes slopes on the centered system while leaving the intercept unpenalized.** Slopes satisfy $`(C + \lambda I) b = c`$ and the intercept recovers as $`b_0 = \bar{y} - m^\top b`$ (Hoerl and Kennard 1970). With `standardize=True`, `solve` works on the correlation matrix so a single $`\lambda`$ applies uniformly regardless of feature units. When $`C`$'s diagonal is uniform (as in correlation form), a penalty grid reuses one eigendecomposition $`C = Q \mathop{\mathrm{diag}}\nolimits(e) Q^\top`$, computing each penalty directly as $`Q \mathop{\mathrm{diag}}\nolimits\!\left(\frac{1}{e + \lambda}\right) Q^\top c`$. Because eigendecompositions lose accuracy relative to the largest eigenvalue on poorly scaled columns, unstandardized unequal-scale solves first diagonally precondition $`C`$ (mirroring Cholesky accuracy). Because a uniform $`\lambda`$ becomes non-uniform after rescaling, each unstandardized penalty runs its own solve. On a rank-deficient Gram at `ridge=0`, `solve` treats equilibrated eigenvalues at or below `d_max * max(k, sqrt(n)) * eps` (with effective sample size `n`) as null directions. Every identified coefficient with zero weight in those null directions keeps its exact least-squares value, every unidentified coefficient returns `nan`, and the intercept returns `nan` whenever feature means load on a null direction.

**Linear equality constraints (`constraints=(R, r)`).** `rheon.gram.solve` accepts the same slope constraint pair $(R, r)$ as `ewridge` and `rls` ($R$ is $q \times k$ of full row rank, $r$ has length $q$, and the intercept stays free). Each penalty enforces $R \beta_{\text{slopes}} = r$ via exact KKT projection, returning `NaN` slopes if $R A R^\top$ is singular (for instance when a constrained column is constant).

**Box bounds and fixed sum (`coef_min`, `coef_max`, `coef_sum`).** `rheon.gram.solve` supports the same per-slope box bounds (`coef_min`, `coef_max`) and sum constraint (`coef_sum`) as `ewridge`, expressed in original feature units even when `standardize=True`, while keeping the intercept free. Internally it calls the exact same Rust primal active-set QP solver as `ewridge`, matching bounded `ewridge` bit for bit. Box or sum bounds cannot be combined with `constraints` and are refused if infeasible.

**`coef_stats` computes classical least-squares standard errors directly from Gram moments:**

```math
\begin{aligned}
\text{resid\_var} &= V - 2 b^\top c + b^\top C b + (b_0 + m^\top b - \bar{y})^2 \\
\hat{\sigma}^2 &= \text{resid\_var} \cdot \frac{n}{n - p} \\
\text{se}_j &= \sqrt{\frac{(C^{-1})_{jj}\,\hat{\sigma}^2}{n}}, \qquad
\text{se}_0 = \sqrt{\frac{(1 + m^\top C^{-1} m)\,\hat{\sigma}^2}{n}}, \qquad
t_j = \frac{b_j}{\text{se}_j}
\end{aligned}
```

Here $`n`$ is `target_n_kish`, $`p`$ is the count of features with nonzero variance plus the intercept, and $`m`$ is the vector of feature means. The trailing term $`(b_0 + m^\top b - \bar{y})^2`$ captures any intercept deviation from the OLS solution $`\bar{y} - m^\top b`$ (zero up to rounding for outputs of `solve`). That guarantees `resid_var` is exact for arbitrary coefficient vectors. Under unit weights and `half_life=float("inf")`, $`n`$ equals the row count and `coef_stats` reproduces NumPy OLS standard errors within `1e-9` ([Fit a ridge from a Gram](how-to/fit-a-ridge-from-a-gram.md)). Because $`\bar{y}`$ is uncorrelated with the slopes under OLS, the intercept variance equals $`\mathop{\mathrm{Var}}\nolimits[\bar{y}] + m^\top \mathop{\mathrm{Var}}\nolimits[b]\, m`$.

**Without an intercept, all statistics use uncentered moments through the origin.** Here $C = \mathbb{E}[z z^\top]$, $c = \mathbb{E}[z y]$, and $V = \mathbb{E}[y^2]$, yielding an exact residual mean square and uncentered `r2` matching statsmodels OLS with no constant.

**Remember that Gram t-statistics inherit every classical OLS assumption:**

| assumption | practical consequence |
|---|---|
| independent homoskedastic errors | autocorrelation or heteroskedasticity understates standard errors; use streaming `emit_robust_se` ([Can its t be trusted?](DIAGNOSTICS.md#can-its-t-be-trusted)) or the cross-block dispersion of [per-block coefficients](#per-block-coefficients) instead |
| time-invariant slopes across pooled blocks | a coefficient jumping from week to week can show an artificially large pooled t (such as `x25`'s pooled t of 20.3 matching constant `x15`'s 20.3 across 201 columns in [Keep weekly Grams of hundreds of features](how-to/fit-weekly-grams-in-one-pass.md#keep-weekly-grams-of-hundreds-of-features)) |
| unpenalized OLS covariance $\hat{\sigma}^2 C^{-1} / n$ | ridge standard errors ignore shrinkage bias, so use ridge t-statistics for relative comparison across features rather than formal hypothesis tests |
| $n$ independent rows | under decay, `n_kish` substitutes for $n$ on unequal correlated weights; treat t-statistics as comparative scores |
| single global intercept | on within-pooled Grams, each block absorbed its own intercept, so intercept standard error and t are `nan` |

## Is the fit determined?

When features are nearly collinear, data fixes only their linear combination while splitting weight arbitrarily across correlated columns. Predictions stay accurate even though individual coefficients become meaningless. `rheon.gram.vif` and `rheon.gram.condition` detect collinearity directly from the Gram, backed by `rheon.gram.correlation` ([Find the columns that leave a fit undetermined](how-to/fit-a-ridge-from-a-gram.md#find-the-columns-that-leave-a-fit-undetermined)).

**Variance inflation factors (VIF) quantify how strongly other features inflate each slope's variance.** $\mathop{\mathrm{VIF}}\nolimits_j = 1 / (1 - R_j^2)$, where $R_j^2$ is the $R^2$ of regressing column $j$ on all remaining features (Marquardt 1970). That vector equals the diagonal of the inverse correlation matrix. Each coefficient's standard error widens by $\sqrt{\mathop{\mathrm{VIF}}\nolimits_j}$ compared to an orthogonal design — a VIF of 10 widens standard errors 3.2×. Treat any VIF above `1e10` as an exact linear dependency whose finite value reflects rounding alone (see [`vif`](https://rheon-dev.github.io/rheon/gram.html#rheon.gram.vif)).

**Belsley condition indexes pinpoint which columns participate in each dependency.** `rheon.gram.condition` scales columns of the uncentered design to unit length and computes singular values $s$, forming condition indexes $s_{\max} / s_j$ alongside variance-decomposition proportions. Following Belsley, Kuh, and Welsch (1980), an index above 30 accompanied by two or more columns exceeding a 0.5 variance share identifies collinearity among those columns. Leaving the design uncentered exposes collinearity with the intercept, such as a feature whose mean dwarfs its variation.

## Choosing columns on the lasso path

Lasso adds an L1 penalty $\lambda \sum_j \lvert b_j \rvert$ to squared error (Tibshirani 1996). Large $\lambda$ zeroes every slope; reducing $\lambda$ brings features into the active set one by one. `rheon.gram` offers two path algorithms: `lars_path` traces exact knots via least angle regression, and `lasso_path` solves a fixed penalty grid via coordinate descent.

**Both algorithms operate on the Gram's standardized correlation form.** Letting $R$ denote the feature correlation matrix and $d$ the standardized centered cross-moments with the target, the lasso minimizes:

```math
f(b) = \frac{1}{2} b^\top R b - d^\top b + \lambda \sum_j w_j \lvert b_j \rvert
```

Each column penalty multiplier $w_j$ defaults to `1` unless supplied via `penalty_weights=`. Returned coefficients are rescaled back into original feature units with the intercept restored. The solution path is piecewise linear in $\lambda$, bending at *knots* where a column enters the active set or drops back to zero (Efron, Hastie, Johnstone, and Tibshirani 2004).

**Use `lars_path` to step through exact entry knots and `lasso_path` for fixed grids, zero weights, or elastic net.** `lars_path` stops after `max_iter` knots beyond its first or upon reaching `max_active` active columns, making it ideal for selecting the first variables to enter. `lasso_path` adds two capabilities beyond piecewise-linear knot tracing: unpenalized columns ($w_j = 0$) that remain active at every penalty, and curved elastic-net paths (`l1_ratio` below 1; Zou and Hastie 2005). See [Choose columns on a Gram's lasso path](how-to/choose-columns-on-the-lasso-path.md#choose-columns-on-a-grams-lasso-path) for timing comparisons and a four-week walkthrough.

**At every knot, LARS is exact while coordinate descent converges to `tol`.** `lasso_path` stops when the largest coordinate step in a sweep falls below `tol` times the target's scale (target standard deviation with an intercept, or root mean square without one). Because standardized coordinates inherit the target's units, this rule is dimensionless: scaling a target and its penalties by a power of two reproduces the exact scaled path bit for bit. However, small steps do not guarantee closeness to the exact optimum on ill-conditioned Grams. At condition number `1e8`, coordinate descent with `tol=1e-14` stopped with its intercept 0.48 away from the exact LARS knot (see [`lars_path`](https://rheon-dev.github.io/rheon/gram.html#rheon.gram.lars_path)). Coordinate descent follows Friedman, Hastie, and Tibshirani (2010).

**Unconverged penalties emit a `ReadinessWarning` listing every penalty that exhausted `max_iter`.** Cyclic coordinate descent shrinks error across two columns of correlation $\rho$ by $\rho^2$ per sweep. In terms of their condition number $\kappa = (1 + \rho)/(1 - \rho)$, $\rho^2 = \left(\frac{\kappa - 1}{\kappa + 1}\right)^2 \approx 1 - \frac{4}{\kappa}$, so each $e$-fold reduction requires roughly $\kappa / 4$ sweeps. Near-duplicate features therefore need either a higher `max_iter` or exact knots from `lars_path`.

## Stability selection over halves of the weeks

A single lasso path can vary substantially across samples. Stability selection runs variable selection across many subsampled halves of the data and retains only columns selected consistently (Meinshausen and Bühlmann 2010). With one Gram per week, forming any half is a single Gram merge — running a hundred halves requires a hundred merges and paths with zero row scans.

**Each half selects every column that becomes active at any knot before the path stops.** Stopping each path at `max_active` captures the union of active sets across the regularization range. Each column $j$'s selection frequency $\pi_j$ is the fraction of halves selecting it, and the stable set keeps columns with $\pi_j \ge \pi_{\text{thr}}$.

**The threshold $\pi_{\text{thr}}$ bounds the expected count of false selections.** Letting $q$ be the mean number of columns selected per half and $p$ the total column count, the expected number $F$ of null columns in the stable set satisfies:

```math
\mathbb{E}[F] \le \frac{q^2}{(2 \pi_{\text{thr}} - 1) p}, \qquad \pi_{\text{thr}} > \frac{1}{2}
```

Meinshausen and Bühlmann prove this bound assuming null columns are exchangeable and selection beats random guessing. Shah and Samworth (2013) remove exchangeability when halves are paired with their complements, bounding null columns whose per-half selection probability is at most $q / p$. [Select columns that hold across the weeks](how-to/select-columns-stably-over-weeks.md) uses complementary pairs: at $q = 8$, $p = 200$, and $\pi_{\text{thr}} = 0.75$, the bound is 0.64.

**Sampling whole weeks respects serial correlation inside each block.** Because stream rows are rarely independent, keeping each week intact makes weeks the sampling unit. The implicit assumption shifts from independent rows to exchangeable weeks, which a sustained regime shift across consecutive weeks can still violate.

**Stability selection controls false discoveries but does not test coefficient constancy.** On forty weeks in [Select columns that hold across the weeks](how-to/select-columns-stably-over-weeks.md), feature `x25` has a coefficient redrawn every week around a nonzero mean and still gets selected on every half. Use [Per-block coefficients](#per-block-coefficients) to check week-to-week slope stability.

### A null for the selection, by sign flips

**Sign-flip null runs calibrate the selection threshold empirically when structured features violate theoretical assumptions.** Shah and Samworth's bound covers only null columns with per-half selection chance at most $q / p$. When a path always picks eight columns from correlated feature families, structured noise columns can exceed that chance. A sign-flip null run draws a random sign per week, negates that week's target, and re-runs selection across every half. Any feature with a consistent cross-week sign loses its signal, while all feature correlations and weekly magnitudes remain intact. Taking the 95th percentile of the maximum selection frequency across null runs guarantees that only 5% of null runs pass any false column — implementing the maximum-statistic sign-flip permutation test of Winkler et al. (2014) with whole weeks as flip units.

**Under within-block pooling, flipping a week's target negates only its cross-moments $c_i$, requiring zero co-moment re-merges.** Feature co-moments, target weights, and target variances stay unchanged, so any sign vector $s_i$ updates only $c = \frac{1}{T} \sum_i T_i s_i c_i$. Passing `target_signs=signs` (shape weeks × draws) to `rheon.gram.solve_subsets(..., within=True, target_signs=signs)` evaluates all subsets across every draw in one pass. Because union pooling would also alter between-week mean gaps under sign flips, `target_signs` requires `within=True`. Across 100 null runs in [Set the threshold from null runs, by sign flips](how-to/select-columns-stably-over-weeks.md#set-the-threshold-from-null-runs-by-sign-flips), the median maximum null frequency still reaches 0.81. Every half selects eight columns, and features with sporadic large weekly effects survive sign flips. A naive 0.75 threshold passes false columns in 76 of 100 null runs, whereas the empirical 95th percentile sets the calibrated threshold at 0.95.

### A screen of its own for each path

**Any feature pre-screen is part of the selection procedure and must run inside every half and every null draw.** Screening on full-sample correlations leaks target signs into subsamples and null runs alike, invalidating empirical calibration.

**Within-block marginal screening uses only per-week vectors and avoids merging matrices.** Computing a column's pooled correlation with a sign-flipped target needs only weekly weights, flipped cross-moments, and column variances. Passing per-path column lists via `rheon.gram.solve_subsets(..., jobs=...)` still merges each half's co-moments just once over the union of requested columns and re-pools cross-moments once per draw. In [Screen the columns again for each half and each null run](how-to/select-columns-stably-over-weeks.md#screen-the-columns-again-for-each-half-and-each-null-run), this runs 2,100 individually screened paths cleanly.

## Per-block coefficients

Fitting each week's Gram individually exposes whether a relationship holds steadily over time or fluctuates wildly beneath a strong pooled t-statistic.

**Fama and MacBeth's (1973) t-statistic treats the sequence of weekly coefficients as a sample.** Across $B$ weekly estimates $b_w$, it divides their mean by $\mathop{\mathrm{sd}}\nolimits(b_w) / \sqrt{B}$. Unlike a pooled standard error, that denominator automatically reflects both within-week error correlation and week-to-week parameter variation. It assumes independent weekly coefficients; if coefficients drift gradually across weeks, substitute Newey and West's (1987) long-run variance for $\mathop{\mathrm{sd}}\nolimits(b_w)^2$.

**Fit per-block regressions only on a compact selected subset.** Fitting 201 columns on a single 504-row week is severely underdetermined, so fit each week on the screened subset instead. On six chosen columns in [Fit each block alone, and read the spread](how-to/select-columns-stably-over-weeks.md#fit-each-block-alone-and-read-the-spread), `x25` (whose true slope changes weekly) drops from a pooled t of 26.2 (indistinguishable from constant `x15`'s 26.3) to a Fama-MacBeth t of just 4.1.

## A compact Gram

The arrays `comoments` (and `lag_comoments` on lagged `ew_cov`) grow as $k^2$ and dominate storage: at 10,000 columns, `comoments` occupies 800 MB per block in float64. Passing `dtype="float32"` to `bank.gram()` rounds entries to relative precision $2^{-24}$ (roughly `6e-8`), cutting size in half. Passing `layout="packed"` stores only the upper triangle of symmetric `comoments`, also cutting size in half; together they shrink `comoments` to one quarter. Because lagged matrices are asymmetric, `lag_comoments` is never packed and shrinks by half under float32 alone. Model state inside the bank always stays full float64. See [Store a compact Gram](how-to/read-grams-from-saved-files.md#choose-a-compact-form) for trade-offs and precision checks.

**Float32 is safe whenever $\kappa \times 6 \times 10^{-8}$ sits well below your required coefficient precision.** Perturbing matrix entries by relative error $\delta$ perturbs linear-system solutions by at most order $\kappa \delta$ (Higham 2002), where $\kappa$ is the correlation matrix's condition number `np.linalg.cond(rheon.gram.correlation(g)[1:, 1:])`. Typical errors are far smaller because rounding offsets across entries. In [Store a compact Gram](how-to/read-grams-from-saved-files.md#choose-a-compact-form), a float32 Gram with condition number 7.8 moved the fit by only `7e-9` of the largest slope against a worst-case bound of `4.7e-7`.

**Packed Grams reproduce full Grams bit for bit.** Internally the engine maintains the lower triangle and mirrors it into the upper triangle, so packing that upper triangle is completely lossless.

## One wide Gram on several threads

Updating a Gram costs $O(k^2)$ per row and dominates runtime once $k$ reaches several hundred or thousand features. On `ewridge` and `ew_cov`, `gram_threads=n` parallelizes each Gram update across up to `n` threads while guaranteeing bit-for-bit identical output at every `n`. The default `"auto"` adapts `n` dynamically from bank thread count and concurrent groups. See [Fit hundreds of features](how-to/fit-hundreds-of-features.md) for tuning `gram_threads` alongside `gram_block_rows`.

**Deterministic tiling guarantees identical floating-point bits at every thread count.** The Gram matrix partitions purely by width $k$ into 256-column diagonal blocks and 128-to-255-column tiles. Every tile executes sequentially on one thread in one fixed summation order regardless of total threads. Factorizations and solves tile the same way, and eigendecompositions run at fixed parallel degree eight. Unit tests verify tiled Gram updates against single-call references across widths 1 to 520, and solves across 1, 3, 8, and 14 threads.

**`gram_threads` shares the bank's own thread pool rather than spawning extra threads.** Pool size $P$ comes from `threads` (or `RHEON_MAX_THREADS`, defaulting to host core count), and an integer `gram_threads` caps threads per spec update. Splitting work when groups already saturate every core adds dispatch overhead without speeding up execution. On 14 groups of 1,000 columns, a separate 8-thread pool actually ran 28% slower than reusing the bank's 8 threads. Under `"auto"`, on each [chunk](GLOSSARY.md#the-model-bank-and-what-it-reads) the bank counts concurrent spec-group tasks $T$. When $2T \le P$, each task may use $\lfloor 2P / T \rfloor$ threads (capped at $P$, giving twice the even share so idle threads help remaining groups); otherwise it uses one. Because the rule depends solely on $T$ and $P$, scheduling is fully deterministic. For time-ordered weekly streams where each chunk holds one week ($T = 1$), `"auto"` hands that single group all $P$ threads.

Against `gram_threads=1`, `"auto"` delivered up to 3.56× speedup when groups under-filled cores and matched single-thread speed when groups already filled them. Each ratio is the median of 11 interleaved fresh-start `fit_predict` rounds across two runs on `ewridge` unless noted. All timings ran on an Apple M4 Pro (14 cores: ten performance, four efficiency; load average 7 to 12):

| bank | `T` | `"auto"` splits into | `1` / `"auto"`, two runs |
|---|---|---|---|
| one group, 2,000 features, 400 rows | 1 | 14 | 2.93, 3.00 |
| the same with `gram_block_rows=256`, 1,024 rows | 1 | 14 | 3.56, 3.51 |
| 4 groups, 800 features, 8,000 rows | 4 | 7 | 1.66, 1.58 |
| 7 groups, 800 features, 7,000 rows | 7 | 4 | 1.09, 1.00 |
| 14 groups, 800 features, 14,000 rows | 14 | 1 | 0.98, 1.00 |
| 28 groups, 800 features, 28,000 rows | 28 | 1 | 1.01, 1.00 |
| the same on `ew_cov` | 28 | 1 | 0.99, 1.00 |
| 56 groups, 800 features, 28,000 rows | 56 | 1 | 1.00, 0.99 |
| 64 groups, 500 features, 64,000 rows | 64 | 1 | 1.01, 0.99 |
| 64 groups, 20 features, 1.6 million rows | 64 | 1 | 1.05, 0.99 |

Rows where `"auto"` chooses 1 thread execute identical single-threaded code, showing only a few percent measurement noise. Forcing all 14 threads at every $T$ slowed 28 groups at 800 features to 0.89× on `ewridge` and 0.91× on `ew_cov`. At 8 to 13 groups, every count from 2 to 14 was even or up to 10% slower, motivating the $2T > P$ cutoff rather than $T \ge P$.

**Multi-threading pays off above 256 columns with `gram_block_rows`, and above 725 columns without it.** Below 256 columns, blocked updates fit inside a single tile. Without row blocking, per-row updates are memory-bound and thread dispatch adds microseconds per row, so widths below 725 stay single-threaded. Overall bank speedup is smaller than Gram speedup alone because the remaining $O(k)$ per-row work runs on one thread.

## Huber regression on a Gram

Because Huber regression down-weights large residuals, its weights change with every residual and cannot be captured in a single pass. Fitting Huber loss over a large file therefore takes multiple passes — two lazy queries per pass (one for residual scale, one for cross-moments). However, you do not need to rebuild a Gram on every pass or for every target. Huber's Algorithm H (1981) reuses one fixed unweighted Gram across every pass and every target ([Run algorithm H over one Gram](how-to/fit-a-ridge-from-a-gram.md#run-algorithm-h-over-one-gram)).

**Applying Huber weights only to target cross-moments is mathematically wrong.** Weighting $x y$ without weighting $x x^\top$ solves $b = (X^\top X)^{-1} X^\top W y$, shrinking down-weighted observations' targets toward zero rather than toward the regression surface. On the stream in [Run algorithm H over one Gram](how-to/fit-a-ridge-from-a-gram.md#run-algorithm-h-over-one-gram) (target level 1,000, true slope 2), that broken iteration diverges to slope −59.4 within 30 passes. True iteratively reweighted least squares must reweight $x x^\top$ too, requiring a fresh Gram per target on every iteration.

**Algorithm H adjusts the response instead of the feature matrix.** Given current coefficients $b$, residuals $r = y - x^\top b$, scale $s$, and cutoff $c$, define the pseudo-response:

```math
y^* = x^\top b + s\,\psi\!\left(\frac{r}{s}\right), \qquad \psi(u) = \mathop{\mathrm{clip}}\nolimits(u, -c, c)
```

Inside the cutoff, $`y^*`$ equals $`y`$; beyond it, $`y^*`$ clamps to $`x^\top b \pm c s`$. Fitting ordinary least squares to $`y^*`$ using the fixed feature Gram produces the next iterate $`b`$. Because the feature Gram never changes, it factors once. Each pass runs one query to estimate $`s`$ and a second query to accumulate $`y^*`$'s mean and centered cross-moments. At convergence, the least-squares normal equation for $`y^*`$ simplifies directly to Huber's estimating equation $`\sum_i x_i \psi(r_i / s) = 0`$, and multiple targets all share the exact same factored Gram.

**Initialize from an estimate that captures the target's level** — either the Gram's OLS fit or the target's median intercept with zero slopes. Starting from $b = 0$ leaves every residual near the target's level. Re-estimating scale from those huge residuals sets $s$ to the level itself, preventing clipping and wasting the first pass as plain OLS. Holding a small external scale (such as noise scale or a `huber` spec's `huber_scale_<t>`) clips every row instead, capping each pass at step $c s$. Starting from $b = 0$ at $s = 0.5$, climbing to a level of 1,000 takes roughly 1,500 passes.

**Re-estimate scale on every pass, preferring MAD over Proposal 2 when outliers are heavy.** The median absolute deviation ($`\mathop{\mathrm{median}}\nolimits(\lvert r \rvert) / 0.6745`$) consistently estimates Gaussian noise standard deviation and resists up to 50% (half) corrupted rows. Medians cannot be merged across blocks, however, and require holding one residual per row during the scale query. Huber's Proposal 2 uses mergeable sums — solving $`\mathop{\mathrm{mean}}\nolimits(\psi(r/s)^2) = \mathbb{E}[\psi(Z)^2]`$ (0.7102 at $`c = 1.345`$ for standard normal $`Z`$) — and matches MAD up to roughly 20% (a fifth) contamination before breaking down. Measured on 2026-10-24 (statsmodels 0.15.0, `RLM` with `HuberT(1.345)`, tolerance `1e-10`, `scale.mad` vs. `HuberScale(d=1.345)` at $`c = 1.345`$) on $`y = 1000 + 2x + 0.5\varepsilon`$ over 20,000 rows with +50 outliers on positive-$`x`$ rows (median slope over seeds 0 to 9; true slope 2):

| rows wild | least squares | MAD | Proposal 2 |
|---|---:|---:|---:|
| 12.4% | 6.960 | 2.124 | 2.129 |
| 20% | 9.975 | 2.317 | 2.392 |
| 25% | 11.978 | 2.889 | 11.825 |

At statsmodels' default `HuberScale()` cutoff (`d = 2.5`), Proposal 2 breaks even earlier — reaching 8.556 before 20% contamination.

**Algorithm H converges to statsmodels' exact Huber solution, needing slightly more passes than IRLS.** With 5% corrupted rows in [Run algorithm H over one Gram](how-to/fit-a-ridge-from-a-gram.md#run-algorithm-h-over-one-gram), Algorithm H matches statsmodels' `RLM` slope of 2.0393 within ten passes from either OLS or the median. Iteratively reweighted least squares (rebuilding the Gram every pass) takes five passes, and a single-pass streaming `huber` spec gives 2.0394 on the same stream.

## Sources

The theoretical properties and numerical bounds on this page draw on the following references:

| source | topic |
|---|---|
| Belsley, D. A., Kuh, E. and Welsch, R. E. (1980). *Regression Diagnostics*. Wiley. | condition indexes and variance-decomposition proportions |
| Chan, T. F., Golub, G. H. and LeVeque, R. J. (1983). Algorithms for computing the sample variance: analysis and recommendations. *The American Statistician* 37(3), 242–247. | pairwise centered moment pooling and cancellation in raw sums |
| Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R. (2004). Least angle regression. *The Annals of Statistics* 32(2), 407–499. | least angle regression, lasso modification, and path knots |
| Fama, E. F. and MacBeth, J. D. (1973). Risk, return, and equilibrium: empirical tests. *Journal of Political Economy* 81(3), 607–636. | per-period coefficient t-statistics |
| Fisher, R. A. (1922). On the mathematical foundations of theoretical statistics. *Philosophical Transactions of the Royal Society of London, Series A* 222, 309–368. | sufficiency of quadratic moments |
| Friedman, J., Hastie, T. and Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate descent. *Journal of Statistical Software* 33(1), 1–22. | warm-started coordinate descent for lasso and elastic net |
| Frisch, R. and Waugh, F. V. (1933). Partial time regressions as compared with individual trends. *Econometrica* 1(4), 387–401. | fixed-effects slopes via block-demeaned regressions |
| Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*, 2nd ed. SIAM. | condition-number perturbation bounds for linear systems |
| Hoerl, A. E. and Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. *Technometrics* 12(1), 55–67. | ridge regression |
| Huber, P. J. (1981). *Robust Statistics*. Wiley. | Algorithm H pseudo-response iteration and Proposal 2 scale |
| IEEE (2019). *IEEE Standard for Floating-Point Arithmetic*, IEEE Std 754-2019. | float32 precision and range |
| Kish, L. (1965). *Survey Sampling*. Wiley. | effective sample size under unequal weights |
| Lovell, M. C. (1963). Seasonal adjustment of economic time series and multiple regression analysis. *Journal of the American Statistical Association* 58(304), 993–1010. | general Frisch-Waugh-Lovell projection theorem |
| Marquardt, D. W. (1970). Generalized inverses, ridge regression, biased linear estimation, and nonlinear estimation. *Technometrics* 12(3), 591–612. | variance inflation factors |
| Meinshausen, N. and Bühlmann, P. (2010). Stability selection. *Journal of the Royal Statistical Society, Series B* 72(4), 417–473. | stability selection and expected false-selection bound |
| Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3), 703–708. | long-run variance for autocorrelated per-block coefficients |
| Shah, R. D. and Samworth, R. J. (2013). Variable selection with error control: another look at stability selection. *Journal of the Royal Statistical Society, Series B* 75(1), 55–80. | complementary-pairs stability selection without exchangeability |
| Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society, Series B* 58(1), 267–288. | lasso regression |
| Welford, B. P. (1962). Note on a method for calculating corrected sums of squares and products. *Technometrics* 4(3), 419–420. | centered online second-moment recursion |
| West, D. H. D. (1979). Updating mean and variance estimates: an improved method. *Communications of the ACM* 22(9), 532–535. | weighted centered moment updates |
| Winkler, A. M., Ridgway, G. R., Webster, M. A., Smith, S. M. and Nichols, T. E. (2014). Permutation inference for the general linear model. *NeuroImage* 92, 381–397. | block sign-flip permutation testing and max-statistic thresholds |
| Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data*, 2nd ed. MIT Press. | within (fixed-effects) panel estimator (chapter 10) |
| Zou, H. and Hastie, T. (2005). Regularization and variable selection via the elastic net. *Journal of the Royal Statistical Society, Series B* 67(2), 301–320. | elastic-net regularization |
