<!-- kind: explanation -->
# Wild values and `outlier_threshold`

This page explains how the `outlier_threshold` and `outlier_features` options keep a wild target or feature value from dominating a fit, what that costs on ordinary data, and where the protection stops. It is for anyone who has set, or is about to set, `outlier_threshold` on a [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads).

**A row far from the rows before it is learned at less than its weight.** `outlier_threshold=5.0` says that a value more than 5 scales from its usual place is far. The option changes no value, and each prediction is made from the row's features as you gave them. Only the weight the row is learned with shrinks, so the row's own target never reaches its own prediction. It is off by default.

This example plants 10 wild targets and 10 wild feature values in 2,000 rows, and fits them with and without the option:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 2,000 rows of y = 1 + 2x + noise (spread 0.5), with 10 wild targets and 10 wild features.
rng = np.random.default_rng(3)
n = 2_000
x = rng.standard_normal(n)
y = 1.0 + 2.0 * x + 0.5 * rng.standard_normal(n)
rows = rng.choice(np.arange(100, n), size=20, replace=False)
y[rows[:10]] += 50.0
x[rows[10:]] += 100.0
pl.DataFrame({"x": x, "y": y}).write_parquet("wild.parquet")

# The same fit with and without the option.
common = dict(targets=["y"], features=["x"], half_life=float("inf"))
bank = rp.ModelBank(
    [
        rp.spec.ewridge("plain", **common),
        rp.spec.ewridge("guarded", outlier_threshold=5.0, **common),
    ]
)
bank.fit(pl.scan_parquet("wild.parquet"))

# The true slope is 2.
for r in bank.coef().filter(pl.col("term") == "x").iter_rows(named=True):
    print(f"{r['spec']}: slope {r['coef']:.2f}")

# The rows learned at less than their weight, and the weight taken from them.
counts = ["outlier_rows_feature", "outlier_weight_feature",
          "outlier_rows_target", "outlier_weight_target"]
for r in bank.summary().filter(pl.col("spec") == "guarded").select(counts).iter_rows(named=True):
    for name, value in r.items():
        print(f"{name}: {value:.2f}" if "weight" in name else f"{name}: {value}")
```

```text
plain: slope 0.04
guarded: slope 1.99
outlier_rows_feature: 10
outlier_weight_feature: 9.97
outlier_rows_target: 20
outlier_weight_target: 9.99
```

## How a row's weight is set

**The row keeps the share of its weight that its worst feature and its worst target leave.** A row of weight $w$ with features $x_j$ and targets $y_t$ is learned at

```math
w \cdot \min_j \min\!\left(1, \frac{L_j^2}{(x_j - m_j)^2}\right) \cdot \min_t \min\!\left(1, \frac{L_t^2}{(y_t - p_t)^2}\right)
```

Here $m_j$ is the usual value of feature $j$, and $p_t$ is the model's prediction of target $t$, made before the row is learned. $L$ is the limit of each column: the distance past which a value counts as far. The two factors multiply, so a row that is far in both is reduced by both. A far feature usually makes a far prediction, so one wild feature value often reduces its row twice.

**The square is what bounds a wild row.** A row at distance $d$ past the limit adds at most $L^2/d$ to the sums that set the coefficients, which falls as the value grows. It adds at most $L^2$ to the sums that variances are read from. A weight that fell only as $L/d$ would bound the first and not the second.

**A target's limit comes from the model's own recent errors.** It is $`L_t = q(c, n)\,s_t`$, where $c$ is `outlier_threshold`. The scale $s_t$ is the root of a decayed mean of squared residuals, each cut at the limit it was judged by. A residual counts in that mean for its row's weight times the decayed weight of the rows before it, because the first errors of a new fit say little about the noise.

**A feature's limit comes from its own recent values.** It is $`L_j = q(c, n - 1)\,\sqrt{v_j\,(n+1)/(n-1)}`$, where $m_j$ and $v_j$ are the decayed mean and variance of the values, each cut at the limit it was judged by. The factor $(n+1)/(n-1)$ allows for the mean and variance being estimates.

**The cut $q$ is wider than $c$ while few rows are behind a scale.** It is the Student's t counterpart of $c$ under a normal distribution, for $\nu$ degrees of freedom:

```math
q(c, \nu)^2 = \nu \left( \exp\!\left( \frac{c^2 \left( \frac{8\nu + 3}{8\nu + 1} \right)^2}{\nu} \right) - 1 \right)
```

The count $n$ is [Kish's effective sample size](../GLOSSARY.md#time) of the rows in the scale. The cut tends to $c$ as $n$ grows, so no minimum number of rows is needed. At $c = 5$ it is 11.3 at 10 rows, 5.34 at 100 and 5.03 at 1,000.

**Three conditions leave a column with no limit,** so its factor is 1. They are: no scale yet, a distance that is only rounding, and a column where one exact value holds most of the memory. That last case covers indicator features and targets that stand still. A value holding over three quarters of the memory is always exempt, and one holding under half never is.

The ranges age at the model's own [half-life](../GLOSSARY.md#time), or with its window. `weight_sum`, `min_weight` and the residual diagnostics follow the weight each row was learned at. A new group, a reset and a new session under `session_gap="reset"` start with no range.

## What to expect

Every figure for `ewridge` with two features comes from simulated lines with noise of spread 0.5, unless a different setup is named.

**One wild value leaves almost no trace.** A target a million noise spreads off, or a feature a million of its spreads off, was injected once, with a half-life of 500 rows. Over rows 30 to 300 after it, the rms distance from the true line was:

| injected | without the option | `outlier_threshold=5` | the same stream without the wild value |
|---|---|---|---|
| a target | 911 | 0.019 | 0.019 |
| a feature | 1.97 | 0.019 | 0.019 |

**A lasting change of level is believed, later.** The new level first looks like a run of wild values. Each capped row widens the scale, so for a memory of $N$ rows (the half-life over $\ln 2$) a change of $D$ scales is believed after about $N \cdot 2 \ln(D/c) / (c^2 - 1)$ rows. In memories, measured at a half-life of 200 rows:

| change of level | `outlier_threshold=5` | `outlier_threshold=3` |
|---|---|---|
| 40 noise spreads | 0.17 | 0.61 |
| a million noise spreads | 1.03 | 3.0 |

With no decay the memory is the whole stream, so a large shift takes a number of rows comparable to all the rows before it. If your data can change level, give the model a finite `half_life`, and use 5.

**A heavy tail costs nothing on average.** With Student's t noise of the same variance as the normal noise, the median error over 10 streams was 0.93 (t3) and 0.97 (t5) times the plain fit's at 5, and 0.87 and 0.91 at 3. One stream in the t3 runs came out 11% worse.

**Skewed noise is another matter.** With noise of mean zero but a long right tail (an exponential with mean 1, shifted down by 1), `outlier_threshold=3` moved the mean prediction down by 0.036. At 5 it moved it by 0.001. The option caps the long side more than the short one.

**A rare value that nothing announces is left out of the mean.** Here the target was 15 noise units higher on a share of rows and no feature said which. A value beyond the limit that recurs in less than $1/c^2$ of the memory (4% at 5, 11% at 3) is not part of the mean:

| share of rows | true mean | without the option | at 5 | at 3 |
|---|---|---|---|---|
| 1% | 0.15 | 0.15 | 0.008 | 0.004 |
| 3% | 0.45 | 0.44 | 0.07 | 0.009 |
| 5% | 0.75 | 0.75 | 0.74 | 0.017 |

**A rare value that a feature announces is learned as usual.** With an indicator feature for the same event on 0.5% or 2% of rows, the error on the event rows was 1.00 to 1.05 times the plain fit's. The first events are far residuals and learn at a reduced weight. Nothing else identifies the indicator's coefficient, so it is learned from them anyway.

**A skewed feature can cost accuracy.** With a log-normal feature whose effect is linear, its large values are real and the option cuts them. The error about the line, at a half-life of 100 rows, was:

| the feature | without the option | at 5 | at 3 |
|---|---|---|---|
| log-normal, spread 1 | 0.053 | 0.054 | 0.059 |
| log-normal, spread 2 | 0.055 | 0.082 | 0.138 |

Take the logarithm of such a feature first, or set `outlier_features=False`. A mostly zero feature is exempt where zero holds over three quarters of the memory: with 2% or 10% nonzero values, no row was capped. A column that sits near one value without being exactly it gets no exemption, so its spikes are read as far.

**Clean normal data is nearly untouched.** At 5 no row of 32,000 was capped, and every prediction equaled the plain fit's. At 3, 0.3% of targets and 0.3% of feature values were capped, and the error moved by under 0.3%. The cost is larger on `krls` (error up 2% at 5 and 10% at 3) and on `amrules` (3 to 6% at 3).

**With the option on, a row takes longer:** about 1.3 times as long in `ewridge` and `rls`, and 1.7 to 1.9 times in `kalman`, at 5 and 20 features.

## Which threshold to set

**Set 5 to guard against wild values, and 3 to treat more rows as far.** A normal value is past 5 scales once in 1.7 million draws, so clean data is left nearly alone. It is past 3 scales 0.27% of the time.

**A threshold under about 2.5 cuts more than a normal distribution's share.** On clean normal data, `outlier_threshold=1.5` capped 23% of targets, where a normal distribution has 13% beyond 1.5 scales. Each threshold compares like this:

| `outlier_threshold` | targets capped | share of a normal beyond it |
|---|---|---|
| 1.5 | 23% | 13% |
| 2 | 5.7% | 4.6% |
| 2.5 | 1.4% | 1.2% |
| 3 | 0.31% | 0.27% |

The scale itself shrinks when so many values are cut, so the limit tightens further. At 1.5 the median error was 20% above the plain fit's, and nearly twice it on one stream. The threshold must be above 1.

**Use `huber` or `quantile` when the wild values are common or one-sided.** The option caps at most $1/c^2$ of the memory. On 8% of rows shifted one way with no decay, `outlier_threshold=5` ended nearly as far off as the plain fit, and 3 held the slope. [`huber`](../models/regression.md#huber--robust-regression) is built for contamination of 5% and more, and [The robust scale](robust-scale.md) shows how it behaves. Use [`quantile`](../models/regression.md#quantile--robust-regression) when you want a median or another quantile of a skewed target instead of a mean.

**`huber` and `quantile` bound a far target and not a far feature, so the option adds the feature part to them.** One feature value a million spreads off left `huber`'s error at 1.97, against 0.019 with `outlier_threshold=5`. For `quantile` the same kind of value left it at 1.00 noise standard deviations, against 0.04 with the option: the median over 40 simulated streams of 4,000 rows at `quantile=0.5`, three features and no half-life. Without the far value the option changed none of their predictions. It does not help a `quantile` fit that loses the rows of a flag, because a flag's values are not far: see [A target that mostly repeats one value](../models/regression.md#a-target-that-mostly-repeats-one-value).

**`pa`, and `sgd` under `loss="epsilon_insensitive"`, need the option where far targets keep coming.** Both learn nothing from a residual inside a tube, which is `eps` of the target's own standard deviation wide, so a far target stops them by widening the tube. By themselves they hold one row to what the rows before it add up to, or to `eps_outlier_threshold` standard deviations of the target where that is more. That covers a few far targets. Without decay each one's doubling stays: at `eps=0.1` the fit still learns after 6 of them and has stopped by 14. Where the noise is strongly skewed, 10 leave it with five to eight times the error. With a half-life of 16 rows or more, far targets more than a half-life apart are absorbed, and closer ones add up; at 5 rows they must be about 12 rows apart. The option gives each far target almost no weight as it comes, so the tube does not see it. Neither covers a target that has held one value so far: its spread is 0, which gives nothing to judge a row by, so the first row to differ is learned whole. If it is far, it stops the fit until the decay forgets it, and without decay for good.

## Limits

**A wild value before the model can judge it is learned in full.** A target is judged only once the model has a prediction and two residuals behind it. For `ewridge` with two features that is the sixth row. It is about the 30th for `krls`, the 50th for `dynamic_factor`, and between the 70th and the 160th for `sarima`. With no decay, a wild value there stays in the fit for the rest of the stream. A half-life forgets it. `sgd` under its quantile and epsilon-insensitive losses guards its first rows by a setting of its own, [`start_outlier_threshold`](../models/regression.md#sgd--stochastic-gradient-descent), which is on by default.

**Wild values among about the first ten rows of a range widen it, and with no decay for good.** A scale built from a handful of rows, one of them wild, is wild too. A wild feature value can also outlast many half-lives, because its effect on the fit grows with the square of its size. `bank.check()` helps here. Its [`dominant_value`](../DATA-QUALITY.md#dominant_value) finding reports a column where one value holds most of the spread, which is how a wild value among the first rows shows.

**After a long gap, the first rows back are judged as a new stream's are.** A gap that leaves under about one row of memory forgets the target's range along with the fit. In a measured gap of 200 half-lives, the first two rows back were judged by the old limit, the third and fourth were not protected, and by the tenth the option worked as before. After a gap of 6 half-lives every row back was protected. On `fm` and `ftrl` at a half-life of 100 rows, a gap of 7 half-lives was enough to leave the second to about the seventh row back partly unprotected. On `fm`, a `gap_cap` of 3 half-lives kept every row protected.

**A target that meets an empty window is learned in full.** Under `window_size`, a gap longer than the window leaves no row in it, and an empty window predicts nothing, whatever prior the model has. The target of the row learned then has no prediction to be judged by. A row held back by `embargo` or `label_clock` meets the window as it was just before the row that releases it.

**`embargo` and `label_clock` of the same delay judge alike, until a silence leaves a held row older than the window.** Both then judge the held row and take it into the ranges, but only `embargo` puts it in the fit, until the next row is predicted. From there the weights of capped rows can differ slightly. On a test stream with silences of 29 and 40 under a window of 30, the two gave no row weights more than 0.012 apart, where a row of full weight has 1.

**Models that read past values predict from the wild value.** `ar`, `vector_ar`, `sarima` and `dynamic_factor` read the target back as a lag or a state. The option protects the fit, but the rows after a wild target are predicted from it.

**Where nothing makes a far value fade, it counts as the same row with its value at the limit.** The pull of a wild row is capped in every case. It shrinks as the value grows only where the residual is judged too, or where the loss is bounded. This affects `ordinal` with a probit link, `tobit` past a censoring limit, the covariances of `ew_class`, and any model under `outlier_features=False`.

**Each feature is judged on its own, so an unusual combination is not seen.** Two features that normally move together can each hold an ordinary value and still make a pair that never occurs. The feature part leaves such a row its full weight, however strongly it pulls on the fit. Where the model judges targets, the row is still capped if its target is far from the prediction. `huber` and `quantile` have no target part.

**`outlier_features=False` leaves the feature's leverage.** The target part judges the residual, so a far feature value on a row the model already predicts badly is capped. A feature that the target does not depend on yet leaves no residual to judge. With a wild value in such a column every 50th row, the error was 8.7 times the clean stream's with `False` and about equal to it with `True`.

**Tree models can take structure from a far value.** `amrules` reads a new rule's mean from one row, so 1 wild row in 600 left 5 later predictions far off. `isotonic` reads a level from one row too, when that row has the lowest or highest feature value. `hat_classifier` and the other tree classifiers split on a far value whatever weight its row carries.

**`fm` already passes over many far feature values, and the option replaces that.** On its own, `fm` learns no coefficient from a row whose feature is past a bound of its own, but the value widens the feature's scale and shortens the steps that follow. That helps while the truth stands still and hurts when it moves. With a half-life of 50 rows and five feature values a million spreads off, the error was 0.76 times the clean stream's without the option and 1.03 times with `outlier_threshold=5`. When two of the coefficients changed sign right after the last wild value, it was 1.37 times without the option and 1.01 times with it.

**Other things to know:**

- Weights that say how precise each row is inflate the count of far rows. With noise variance proportional to `1/w` and log-normal weights of spread 1, 1.3% of clean rows were capped at 5.
- Under `prior_from`, set the option on both the spec and the one it reads.
- A state file loads only under the same `outlier_threshold` and `outlier_features`.

## Which models refuse the option

**A model refuses the option where a far value is what it measures, or where less weight does not hold a far value back.** The refusal names the reason:

| models | reason |
|---|---|
| `amf_regressor` | the first row in a cell sets the cell's prediction, however little that row weighs |
| `amf_classifier` | a class has no distance from its prediction to judge, and less weight on a row with a far feature value does not change what its trees learn |
| `glm` under `poisson` (its default), `gamma`, `tweedie` or `inverse_gaussian`, and `kalman` under `poisson`, `gamma` or `tweedie` | a far feature value moves the predicted mean exponentially, up or down, so a row of little weight still moves the fit. Under a link other than the log, it takes the mean to the edge of its range, with the same result |
| `glm` under `binomial` or `negative_binomial` with `link="identity"` | a far feature value takes the predicted mean to the edge of its range, where a row of little weight still moves the fit |
| `ordinal` under `link="cloglog"` | a far feature value pulls on the fit exponentially, so a row of little weight still moves the fit |
| `garch`, `dcc`, `deco` | a large return enters the variance whatever the row's weight |
| `ew_cov`, `ewm_moments`, `pca`, `corrchange`, `dependence`, `spectral` | they estimate the values' own moments, and giving far rows less weight would understate the spread |
| `realized`, `power_variation`, `rcov` | a jump is part of what they measure |
| `tdigest`, `ddsketch`, `marginal`, `dist_fit` | they describe the values' own distribution, far values among them |
| `kmeans`, `micro`, `gmm`, `half_space_trees`, `random_cut_forest`, `bocpd` | a point far from the others is what they look for |
| `seqtest`, `hmm`, `hawkes`, `bandit`, `audit` | they read the values as evidence, each as it comes |

**Some models take only the features.** `huber` and `quantile` bound a far target themselves, as `sgd` does under its Huber and quantile losses. A class has no distance from a prediction, so classifiers judge only features. The spread of a count target grows with its mean, so models of counts (`negative_binomial`, `sgd` under `poisson`) judge only features too. On all of these, `outlier_features=False` is refused. A wrapper such as `online_bagging_regressor` takes what its base model takes.

## See it working

**`summary()` counts what the option did.** It reports four columns per group and spec, shown in the example at the top:

| column | what it counts |
|---|---|
| `outlier_rows_feature` | rows learned at less than their weight because a feature was far |
| `outlier_weight_feature` | the weight those rows lost to their features |
| `outlier_rows_target` | rows learned at less than their weight because a target was far |
| `outlier_weight_target` | the weight lost to targets, after the features' share is taken |

Under `label_clock` the four also count a far row whose label came after the row had left the window, though the fit never takes that row. Such a row also counts at its lower weight in `r2`, `ic` and `hit_rate`, which have no window.

In the example, `outlier_rows_target` is 20 and not 10, because a wild feature value also makes a far prediction. A count that keeps rising over a long stream means the data has a heavier tail, a skewed feature or a shifting level, and is worth a look before the threshold is lowered.

The API page for [`rheon.spec`](https://rheon-dev.github.io/rheon/spec.html) lists both parameters, and [`ModelBank.summary`](https://rheon-dev.github.io/rheon/bank.html) lists the columns.
