# The perceptron leaf's step (982)

**Question:** build step A or step B below? Recommended: **A**, because the brief says clean streams must not get worse, and only A holds that.

## The defect

The leaf predicts `y_hat = m + s (b + w . z)`, with `m`, `s` the target's running mean and spread and `z` the standardized features. On a
row it takes the implicit step in the units before the row,

```text
e = (y - y_hat) / s        a = eta / (1 + eta n2)        n2 = 1 + |z|^2        b += a e,  w += a e z
```

and only then moves `m` and `s`. The step is taken in units of `s` and read in units of the new spread `s'`. The prediction at the row so
moves by `(s'/s) a n2` of the row's residual, not by the `a n2 < 1` the implicit step promises. After `n` rows a target `D` away gives
`s' ~ D / sqrt(n)`, and the move is `~ a n2 D^2 / (s sqrt(n))`: the square of `D`.

It is not only wild rows. At 3 to 50 rows an ordinary row can move `s` by several times, and clean streams then overshoot too: with 3 rows
learned the leaf alone errs by 22.7 RMS today and 2.6 for a step taken in the new units (the median of 20 batches of 10,000 clean streams).

## The two steps

Both keep the residual, the feature scores and `a` as they are, and scale the step alone by a factor `g`. `s'` is the spread the row's own
update gives, computed before the step from the same two Welford lines. No state is added, and `w_sum`, `m`, `s` move as today.

- **A, never past the target:** `g = min(1, s / (s' a n2))`. The move at the row is `min((s'/s) a n2, 1)` of its residual. This restores the
  bound the implicit step has in fixed units. Every row that does not overshoot takes today's step to the bit.
- **B, the step converted:** `g = s / s'`. The move at the row is exactly `a n2` of its residual, as if the spread had not moved.

In both, the error after a wild target is linear in it. B moves by `a n2` (about 0.07 at 3 features and the default rate) where A moves by
up to 1, so B is about 9 times nearer after a wild target. B also changes every ordinary step a little, and so warms up more slowly: today's
overshoot works as a somewhat larger learning rate on a young leaf.

Neither helps with a wild *feature*: the step on that row is already bounded (`a ~ 1 / n2`). What remains there is the feature's inflated
spread, which hides its slope until it washes out; that is the same with every step, and today.

Two other forms were measured and dropped. Moving the moments first and then stepping wholly in the new units is as good after a wild target
but its error over the first 300 rows is 15% larger on the median clean stream (leaf alone; B 5%, A 1% smaller than today), since the row's own pull on the means shrinks its residual and scores. Rescaling the
slopes to keep the fitted function fixed as the units move is 1.7 times better after a wild target, but a feature 1e6 off then moves the
predictions by 1e4, where today they do not move.

## Measured

Target `1 + 2 x0 - x1 + x2/2 + 2 [x0 > 0] + 0.5 N(0,1)`, three standard normal features, 300 rows, the wild row, 1500 rows. "Wild" sets that
row's target (or `x0`) to the value named. Error is the prediction against the noiseless target. 60 streams (12 for `arf`), on the models
themselves with the step switched, default settings but for the leaf mode named. `online_bagging_regressor` was not run: it holds
`hoeffding_tree_regressor` members.

### Clean streams: error over today's, median of streams / RMS over streams (1.000 is no change)

| model | step | rows 1–300 | 301–320 | 321–400 | 401–800 | 801–1800 |
|---|---|---|---|---|---|---|
| tree model | A | 0.999 / 0.938 | 0.996 / 0.988 | 1.000 / 0.993 | 0.989 / 0.994 | 1.000 / 0.999 |
| tree model | B | 1.025 / 0.965 | 0.991 / 0.986 | 0.995 / 0.990 | 0.985 / 0.992 | 0.999 / 0.999 |
| tree adaptive | A | 1.000 / 0.975 | 0.996 / 0.988 | 1.000 / 0.993 | 0.989 / 0.994 | 1.000 / 0.999 |
| tree adaptive | B | 1.026 / 1.003 | 0.991 / 0.986 | 0.995 / 0.990 | 0.985 / 0.992 | 0.999 / 0.999 |
| hat adaptive | A | 0.987 / 0.947 | 0.984 / 0.982 | 0.988 / 0.987 | 0.985 / 0.994 | 0.997 / 0.999 |
| hat adaptive | B | 1.020 / 0.971 | 0.978 / 0.978 | 0.987 / 0.984 | 0.983 / 0.994 | 0.997 / 0.998 |
| amrules adaptive | A | 0.991 / 0.973 | 0.993 / 0.946 | 1.009 / 0.973 | 1.000 / 0.994 | 0.985 / 0.974 |
| amrules adaptive | B | 1.013 / 1.003 | 1.048 / 0.987 | 1.034 / 1.010 | 1.002 / 1.001 | 1.028 / 0.996 |
| arf adaptive | A | 0.944 / 0.977 | 0.988 / 0.994 | 1.000 / 0.990 | 1.000 / 0.997 | 1.000 / 0.995 |
| arf adaptive | B | 0.934 / 0.986 | 0.983 / 0.985 | 0.990 / 0.982 | 0.993 / 0.994 | 0.995 / 0.992 |

### After a wild row: RMS error over today's clean stream's, by rows after it

| model | row | step | 1–20 | 21–100 | 101–500 | 501–1500 |
|---|---|---|---|---|---|---|
| tree model | target 1e3 | today | 1e3 | 741 | 274 | 29 |
| tree model | target 1e3 | A | 801 | 528 | 189 | 21 |
| tree model | target 1e3 | B | 98 | 67 | 32 | 6.58 |
| tree model | target 1e6 | today | 1e9 | 7e8 | 3e8 | 3e7 |
| tree model | target 1e6 | A | 9e5 | 6e5 | 2e5 | 2e4 |
| tree model | target 1e6 | B | 1e5 | 7e4 | 3e4 | 7e3 |
| tree model | target 1e9 | today | 1e15 | 7e14 | 3e14 | 3e13 |
| tree model | target 1e9 | A | 9e8 | 6e8 | 2e8 | 2e7 |
| tree model | target 1e9 | B | 1e8 | 7e7 | 3e7 | 7e6 |
| tree model | feature 1e6 | today | 3.24 | 2.87 | 3.44 | 3.66 |
| tree model | feature 1e6 | A | 3.24 | 2.86 | 3.44 | 3.66 |
| tree model | feature 1e6 | B | 3.23 | 2.86 | 3.44 | 3.66 |
| tree adaptive | target 1e3 | today | 292 | 10 | 16 | 11 |
| tree adaptive | target 1e3 | A | 222 | 10 | 13 | 7.65 |
| tree adaptive | target 1e3 | B | 37 | 10 | 13 | 5.75 |
| tree adaptive | target 1e6 | today | 3e8 | 1e4 | 1e4 | 1e4 |
| tree adaptive | target 1e6 | A | 2e5 | 1e4 | 1e4 | 6e3 |
| tree adaptive | target 1e6 | B | 3e4 | 1e4 | 1e4 | 7e3 |
| tree adaptive | target 1e9 | today | 3e14 | 1e7 | 1e7 | 1e7 |
| tree adaptive | target 1e9 | A | 2e8 | 1e7 | 1e7 | 6e6 |
| tree adaptive | target 1e9 | B | 3e7 | 1e7 | 1e7 | 7e6 |
| tree adaptive | feature 1e6 | today | 2.69 | 2.98 | 4.55 | 5.64 |
| tree adaptive | feature 1e6 | A | 2.69 | 2.98 | 4.55 | 5.64 |
| tree adaptive | feature 1e6 | B | 2.69 | 2.98 | 4.55 | 5.63 |
| hat adaptive | target 1e3 | today | 1e3 | 27 | 81 | 43 |
| hat adaptive | target 1e3 | A | 273 | 27 | 75 | 24 |
| hat adaptive | target 1e3 | B | 80 | 27 | 50 | 8.83 |
| hat adaptive | target 1e6 | today | 1e9 | 3e4 | 8e4 | 4e4 |
| hat adaptive | target 1e6 | A | 3e5 | 3e4 | 7e4 | 2e4 |
| hat adaptive | target 1e6 | B | 7e4 | 3e4 | 5e4 | 9e3 |
| hat adaptive | target 1e9 | today | 1e15 | 3e7 | 8e7 | 4e7 |
| hat adaptive | target 1e9 | A | 3e8 | 3e7 | 7e7 | 2e7 |
| hat adaptive | target 1e9 | B | 7e7 | 3e7 | 5e7 | 9e6 |
| hat adaptive | feature 1e6 | today | 3.18 | 3.72 | 4.94 | 4.76 |
| hat adaptive | feature 1e6 | A | 3.18 | 3.71 | 4.94 | 4.76 |
| hat adaptive | feature 1e6 | B | 3.18 | 3.71 | 4.94 | 4.76 |
| amrules adaptive | target 1e3 | today | 569 | 17 | 13 | 4.29 |
| amrules adaptive | target 1e3 | A | 176 | 17 | 13 | 3.58 |
| amrules adaptive | target 1e3 | B | 31 | 17 | 12 | 2.81 |
| amrules adaptive | target 1e6 | today | 6e8 | 2e4 | 1e4 | 4e3 |
| amrules adaptive | target 1e6 | A | 2e5 | 2e4 | 1e4 | 3e3 |
| amrules adaptive | target 1e6 | B | 3e4 | 2e4 | 1e4 | 2e3 |
| amrules adaptive | target 1e9 | today | 6e14 | 2e7 | 1e7 | 4e6 |
| amrules adaptive | target 1e9 | A | 2e8 | 2e7 | 1e7 | 3e6 |
| amrules adaptive | target 1e9 | B | 3e7 | 2e7 | 1e7 | 2e6 |
| amrules adaptive | feature 1e6 | today | 1.62 | 2.07 | 3.26 | 2.52 |
| amrules adaptive | feature 1e6 | A | 1.62 | 2.07 | 3.26 | 2.52 |
| amrules adaptive | feature 1e6 | B | 1.63 | 2.08 | 3.26 | 2.52 |
| arf adaptive | target 1e3 | today | 2e3 | 15 | 6.06 | 1.09 |
| arf adaptive | target 1e3 | A | 294 | 15 | 6.09 | 1.08 |
| arf adaptive | target 1e3 | B | 43 | 14 | 6.28 | 1.06 |
| arf adaptive | target 1e6 | today | 2e9 | 2e4 | 6e3 | 1.09 |
| arf adaptive | target 1e6 | A | 3e5 | 2e4 | 6e3 | 1.08 |
| arf adaptive | target 1e6 | B | 4e4 | 1e4 | 6e3 | 1.07 |
| arf adaptive | target 1e9 | today | 2e15 | 2e7 | 6e6 | 1.09 |
| arf adaptive | target 1e9 | A | 3e8 | 2e7 | 6e6 | 1.08 |
| arf adaptive | target 1e9 | B | 4e7 | 1e7 | 6e6 | 1.07 |
| arf adaptive | feature 1e6 | today | 1.37 | 1.18 | 1.10 | 1.12 |
| arf adaptive | feature 1e6 | A | 1.37 | 1.18 | 1.10 | 1.11 |
| arf adaptive | feature 1e6 | B | 1.37 | 1.17 | 1.09 | 1.11 |

"tree adaptive" serves the mean or the leaf, whichever has erred less lately, so its later blocks are mostly the mean's own error, which no
step changes. Features 1e3 and 1e9 off are in the leaf's table
below only.

### The leaf alone, with a half-life

All these models refuse `half_life`, so in them the leaf never decays. For the half-lives asked for, the leaf's sums were decayed by hand in a
copy of its arithmetic (no jump in the target; the median of 300 streams, over today's clean stream's).

| half-life | row | step | before | 1–20 | 21–100 | 101–500 | 501–1500 |
|---|---|---|---|---|---|---|---|
| none | clean | today | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| none | clean | A | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 |
| none | clean | B | 1.05 | 0.99 | 1.00 | 1.00 | 1.00 |
| none | target 1e3 | today | 1.00 | 7e3 | 3e3 | 300 | 1.14 |
| none | target 1e3 | A | 0.99 | 4e3 | 2e3 | 197 | 1.13 |
| none | target 1e3 | B | 1.05 | 486 | 222 | 22 | 1.14 |
| none | target 1e6 | today | 1.00 | 7e9 | 3e9 | 3e8 | 1e5 |
| none | target 1e6 | A | 0.99 | 5e6 | 2e6 | 2e5 | 224 |
| none | target 1e6 | B | 1.05 | 5e5 | 2e5 | 2e4 | 229 |
| none | target 1e9 | today | 1.00 | 7e15 | 3e15 | 3e14 | 1e11 |
| none | target 1e9 | A | 0.99 | 5e9 | 2e9 | 2e8 | 2e5 |
| none | target 1e9 | B | 1.05 | 5e8 | 2e8 | 2e7 | 2e5 |
| none | feature 1e3 | today | 1.00 | 19 | 20 | 20 | 20 |
| none | feature 1e3 | A | 0.99 | 19 | 20 | 20 | 20 |
| none | feature 1e3 | B | 1.05 | 19 | 20 | 20 | 20 |
| none | feature 1e6 | today | 1.00 | 19 | 20 | 21 | 20 |
| none | feature 1e6 | A | 0.99 | 19 | 20 | 21 | 20 |
| none | feature 1e6 | B | 1.05 | 19 | 20 | 21 | 20 |
| none | feature 1e9 | today | 1.00 | 19 | 20 | 21 | 20 |
| none | feature 1e9 | A | 0.99 | 19 | 20 | 21 | 20 |
| none | feature 1e9 | B | 1.05 | 19 | 20 | 21 | 20 |
| 30 | clean | today | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 30 | clean | A | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 |
| 30 | clean | B | 1.05 | 0.99 | 0.99 | 1.00 | 1.00 |
| 30 | target 1e3 | today | 1.00 | 1e4 | 3e3 | 128 | 1.01 |
| 30 | target 1e3 | A | 0.99 | 3e3 | 829 | 33 | 1.01 |
| 30 | target 1e3 | B | 1.05 | 717 | 216 | 7.83 | 1.01 |
| 30 | target 1e6 | today | 1.00 | 1e10 | 3e9 | 1e8 | 421 |
| 30 | target 1e6 | A | 0.99 | 3e6 | 8e5 | 3e4 | 3.60 |
| 30 | target 1e6 | B | 1.05 | 7e5 | 2e5 | 9e3 | 3.58 |
| 30 | target 1e9 | today | 1.00 | 1e16 | 3e15 | 1e14 | 4e8 |
| 30 | target 1e9 | A | 0.99 | 3e9 | 8e8 | 3e7 | 251 |
| 30 | target 1e9 | B | 1.05 | 7e8 | 2e8 | 9e6 | 274 |
| 30 | feature 1e3 | today | 1.00 | 12 | 12 | 9.56 | 1.02 |
| 30 | feature 1e3 | A | 0.99 | 12 | 12 | 9.56 | 1.02 |
| 30 | feature 1e3 | B | 1.05 | 12 | 12 | 9.58 | 1.01 |
| 30 | feature 1e6 | today | 1.00 | 12 | 12 | 12 | 7.87 |
| 30 | feature 1e6 | A | 0.99 | 12 | 12 | 12 | 7.86 |
| 30 | feature 1e6 | B | 1.05 | 12 | 12 | 12 | 7.86 |
| 30 | feature 1e9 | today | 1.00 | 12 | 12 | 12 | 11 |
| 30 | feature 1e9 | A | 0.99 | 12 | 12 | 12 | 11 |
| 30 | feature 1e9 | B | 1.05 | 12 | 12 | 12 | 11 |

## What moves if built

Under A: predictions of `hoeffding_tree_regressor`, `hat_regressor`, `amrules`, `online_bagging_regressor` and `arf_regressor` with a
standardized perceptron leaf, on streams where some row overshoots (mostly a leaf's first rows) and from that row on; the rest keep their
bits. Under B: every such prediction. A saved state loads and goes on under the new step from what it holds (rule 5 (c)); the layout does
not change. Tests: the move at the row against its residual in exact rationals, on each side of `s' a n2 = s`; error growing by 1e3 per 1e3
of the target, not 1e6; clean streams to the bit where no row overshoots.
