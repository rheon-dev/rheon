# Design: an online calibration of the pooled forecast of a boosted ensemble

Fable, 2026-12-12, for the coordinator. A design, not an implementation: no
source file in the repo was edited. Every figure below is from a scratch copy
of `rheon-core` built outside the repo from the pool-lean branch
(`ensemble-pool-lean`, `a63dc1623`, PLAN 608), unless a line says otherwise.
Section 10 says how each was made and where the scripts are.

## 0. The design in brief

- **What is calibrated**: the wrapper's pooled class probabilities `p`, after
  (a)'s lean, at the seam `score_into` names. Binary and multi-class alike.
- **The map**: a power of the pool, renormalised, mixed with the uniform
  forecast: `q_k = (1 - g) p_k^b / sum_c p_c^b + g / K`. `b` is a temperature
  on the pool's log-probabilities, `g` a ceiling on its confidence. `b = 1,
  g = 0` is the identity. The map keeps the order of the classes, so the
  emitted class never moves.
- **The fit**: no optimiser. A fixed grid of 15 temperatures by 7 ceilings
  (105 maps); the emitted forecast is the Bayes mixture of the 105 maps'
  forecasts, each map weighted by the likelihood it gave the labels so far,
  and after each labelled row a share `1 / (t + 1)` of the weights returns to
  the uniform prior so the fit can follow a pool that changes. No step size,
  no decay constant, no warm-up gate, nothing to converge.
- **State**: 108 `f64` (864 bytes), whatever `K`. **Cost**: 0.12 us a row at
  `K = 2`, 2 to 3% of a ten-tree wrapper's step.
- **Measured on E1** (50 seeds, rows 500 to 2000, ten `nba` Hoeffding trees):

  | wrapper | log loss as built with (a) | calibrated | confidence / accuracy | seeds with confidence over 3 se from accuracy | first member |
  |---|---|---|---|---|---|
  | `oza_boost` | 0.5555 | 0.4994 | 0.765 / 0.770 | 0 of 50 (was 50) | 0.5066 |
  | `adwin_boost` | 0.5582 | 0.5030 | 0.763 / 0.768 | 0 of 50 (was 50) | 0.5066 |
  | `bole` | 0.5739 | 0.5028 | 0.756 / 0.766 | 0 of 50 (was 50) | 0.6595 |
  | `bole` + ADWIN | 0.5746 | 0.5060 | 0.755 / 0.765 | 0 of 50 (was 50) | 0.6555 |

  My crude one-temperature figures in Q5 (0.519, 0.554) understated what an
  online fit reaches.
- **Composition with (a)**: lean, then calibrate. One joint fit over the two
  pooled forecasts (shares, naive Bayes) gains nothing over that order
  (section 5). A different second source does gain, on imbalanced and
  drifting streams, and I bring it as an open choice (section 5, form B).
- **Bags**: the same component suits them. It repairs `lev_bag` (13 of 50
  seeds off by more than 3 se become 0) and costs `oza_bag` 0.001 of log
  loss where nothing was wrong (section 8).
- **What it does not fix** (section 9): about one point of under-confidence
  remains on BOLE; "no worse than its first member" holds on E1 and is not
  an invariant; on the imbalanced stream ADWIN boosting's calibrated pool is
  still 0.017 worse than its first member.

## 1. What is wrong, from first principles

The boosted pool is `p = sum_m a_m p_m / sum_m a_m`, the members' class
probabilities weighted by `a_m = ln((1 - eps_m) / eps_m) + ln(C - 1)`
(SAMME's weight; uniform over the reading members when none has a vote).
Three facts make it a vote share and not a forecast.

1. **Boosting's sum lives on the log-odds scale.** Friedman, Hastie and
   Tibshirani (2000) show AdaBoost fits an additive model `F(x) = sum a_m
   h_m(x)` to half the log-odds: `P(y = 1 | x) = 1 / (1 + exp(-2 F))`.
   Dividing by `sum a_m` to get a share in `[0, 1]` discards the scale of
   `F`. What is left is a monotone score whose slope against the log-odds is
   unknown. Niculescu-Mizil and Caruana (2005) measured the consequence:
   boosted scores have a sigmoid reliability curve and need a slope refitted.
2. **Later members forecast a different stream.** Member `m` learns the rows
   the earlier members missed, at raised weight. Its probabilities are right
   for that tilted stream and sit near uniform on the stream that is scored.
   Each one pulls the pool toward `1 / K`, more with every member.
3. **A linear pool is under-confident even when its members are right.**
   Ranjan and Gneiting (2010): a weighted mean of calibrated, distinct
   forecasts is under-dispersed, and no choice of weights repairs it; it
   takes a non-linear map of the pool.

So the pool carries the right order and the wrong scale. The measured
picture agrees: accuracy 0.77 at confidence 0.61 to 0.63 on E1, on every one
of 50 seeds, and the class the pool picks is as good as any member's.

(a) does not change this and was not meant to. The lean picks between two
pools that are both vote shares: with (a) as built the boosted wrappers are
still 14 to 16 points under-confident on E1, on 50 seeds of 50.

## 2. The family

### What a calibration map of this pool must do

- Keep the class. The order of the pooled probabilities is the vote; the
  calibration is of the scale.
- Hold the identity, so a pool that is already a forecast (a bag of stable
  learners) is left alone at a bounded cost.
- Treat the classes alike. The classes' priors are the members' business; a
  map with a term per class would re-fit them at the pool and could move the
  class.
- Have a state that does not grow with `K` or the stream.

### The power of the pool: one temperature

`q_k = p_k^b / sum_c p_c^b`. It is temperature scaling (Guo et al. 2017)
with the pool's log-probabilities as logits. In two classes it is
`logit(q) = b logit(p)`: Platt's slope with no intercept, and beta
calibration (Kull et al. 2017) with its two shape parameters equal. It is
the one-parameter family that meets all four requirements, and `b > 1` is
the sharpening that facts 1 to 3 call for.

### The ceiling: why one temperature is not enough

Measured on a long run (`e1long`, 20,000 rows): the pool's reliability
curve saturates. Where the vote is lopsided the pool is right 95% of the
time and no more, because E1 flips 5% of its labels and no forecast can be
righter than the labels. A power sends `p -> 1` to `q -> 1`, so one
temperature must choose between the middle of the curve and its ends. The
second parameter is the calibration map of a lapse: with probability `g` the
label is drawn uniformly, whatever the pool says.

```text
q_k = (1 - g) p_k^b / sum_c p_c^b + g / K          b > 0, 0 <= g < 1
```

It keeps the order (`g < 1`), holds the identity (`b = 1, g = 0`), treats
the classes alike, and makes the loss finite where the pool puts an exact
zero on the class that occurs. On `e1long`, `oza_boost`: one temperature
0.3545 with confidence 2.5 points under accuracy; with the ceiling 0.3353
and 0.5 points.

The exact zeros matter by themselves. In its first rows a pool whose
members have seen one class puts probability 1 on it; this happens once to
three times a seed. Scored with a clip at `1e-15`, the pool as built loses
4 to 10 nats a row over rows 0 to 9; calibrated, 0.9 to 1.7 (section 4,
"Warm-up").

### What was tried and set aside

Hindsight fits first (the best fixed parameters, fitted on the scored rows
themselves, so an upper bound on any online rule), then online.

| family | outcome |
|---|---|
| softmax of the pool, `q ~ exp(b p)` | equal to the power in two classes; at `K = 4`, and where the pool is already calibrated, 0.007 to 0.038 worse than the uncalibrated pool. Out. |
| a temperature on the vote total as well | worse than the power. Out. |
| discrete vote shares (each member's class, not its probabilities) | worse: throws away the members' confidence. Out. |
| the log pool (geometric mean of the members) | worse than the power of the linear pool. Out. |
| temperature and bias (Platt in two classes, a bias a class beyond) | the bias gains at most 0.004 in hindsight, moves the class, and re-fits the class priors. Out. |
| vector and matrix scaling, Dirichlet calibration | `K` to `K^2` parameters to identify online, state grows with `K`, and they move the class. Out, unless class-wise reliability fails on real multi-class data (section 9). |
| isotonic | unbounded state unless binned, no canonical form past two classes. As an in-sample bound it shows what no monotone map can do (section 9, the stable base learner). Out. |
| re-weighting the members (stacking) | not a calibration: it changes the vote, and so the class. A different project. |

## 3. The fitting rule

### Why not gradient steps, and why not sufficient statistics

- **Log-loss gradient steps on `(b, g)`** need a step size. Any schedule is
  a constant tuned on test data, and the right one differs by two orders
  between a 2,000-row stream and a long one.
- **A decayed sufficient-statistic fit** does not exist in the form the
  lean has: the log loss of a power map, `-b ln p_y + ln sum_c p_c^b`, is
  not a finite sum of fixed functions of the data times functions of `b`.
  The nearest thing, a recursive Newton step on a running quadratic, I
  built: it needs a gate for early rows (while every row so far is classed
  right, the likelihood rises in `b` without bound, the separable case of a
  logistic fit) and a discount constant for drift. The exact leader (refit
  to all rows, no forgetting) was 4 to 5 points under-confident on BOLE,
  because the temperature the pool needs rises as the members learn.
- **But the loss at a fixed `(b, g)` is a sum over rows**, so the cumulative
  likelihoods of a fixed set of maps are a sufficient statistic of bounded
  size. That is the rule.

### The rule: a Bayes mixture over a fixed grid, with a share

Grid, 15 by 7:

```text
b_j in { 1/4, 3/8, 1/2, 3/4, 1, 3/2, 2, 3, 4, 6, 8, 12, 16, 24, 32 }
g_i in { 0, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2 }
```

State: the posterior `pi[j][i]` (105 numbers, positive, summing to 1,
uniform at the start), and three sums `W1`, `W2`, `N` (0 at the start).

**Read** (every row the pool reads; nothing is written):

```text
r_k    = p_k / max_c p_c
s_jk   = r_k^(b_j) / sum_c r_c^(b_j)                       j = 1..15
q_k    = sum_j A_j s_jk + G / K
A_j    = sum_i pi[j][i] (1 - g_i)        G = sum_ji pi[j][i] g_i
```

**Learn** (a row with a class `y`, weight `w > 0`, whose pool was read):

```text
W1 += w        W2 += w^2        eta = min(1, w W1 / W2)
l_ji      = (1 - g_i) s_jy + g_i / K          the map's probability of y
pi~[j][i] = pi[j][i] l_ji^eta                 Z = sum_ji pi~[j][i]
N  += eta      alpha = eta / (1 + N)
pi[j][i]  = (1 - alpha) pi~[j][i] / Z + alpha / 105
```

At unit weights `eta = 1`, `alpha = 1 / (t + 1)` after the `t`-th labelled
row, and `Z` is `q_y`, the probability the emitted forecast gave the label.

`Z > 0` always: a map with `g_i > 0` gives every class at least `g_i / K`,
and the share keeps every `pi[j][i] >= alpha / 105 > 0`. So there is no
division to guard by a condition, though `sound()` should still hold the
posterior positive, finite and summing to 1.

### What the rule guarantees

It is the forward filter of a model in which the right map is redrawn from
the grid, uniformly, with probability `alpha_t` after row `t` (fixed share,
Herbster and Warmuth 1998, with a decreasing share). For log loss a Bayes
mixture's loss telescopes, so at unit weights, against any sequence of grid
maps that changes `m` times, after rows `t_1 .. t_m`:

```text
loss(emitted) - loss(sequence) <= (m + 1) ln 105 + ln T + sum_i ln(t_i + 1)
```

over `T` labelled rows, for every data sequence: no assumption on the
stream. Against one fixed map it is `ln 105 + ln T` nats in total: at most
0.0061 a row at 2,000 rows and 0.0007 at 20,000. Since the identity is on
the grid, that is also the most the calibrator can cost a pool that needed
nothing. Measured on `oza_bag`: 0.0010 at rows 500 to 2000, 0.0003 on
20,000 rows.

With `eta < 1` the same bound holds for the `eta`-weighted losses
(`sum pi l^eta <= (sum pi l)^eta` for `eta <= 1`). It fails for `eta > 1`,
which is one reason the exponent is capped.

### Where the constants are

"No free constant where possible." What is left:

- **The share `1 / (t + 1)`** is not tuned. It is the schedule under which
  the prior puts the last change at a uniformly random past row, so the
  rule has no time scale of its own. Without the share the fit lags a pool
  whose temperature moves: over 30 configurations the mean log loss was
  0.6901 with 21.9% of seeds over 3 se, against 0.6857 and 3.5% with it. A
  fixed discount tuned by hand did no better than the share.
- **The grid** is the one real choice. Its range: the posterior mean
  temperature measured 1.1 to 6.5 at 2,000 to 6,000 rows over every stream
  and wrapper, the ceiling 0.015 to 0.30; the nodes run 1/4 to 32 and 0 to
  1/2. Its spacing: alternate ratios 3/2 and 4/3. Halving the temperature
  nodes (ratio 2) cost 0.0006 of log loss and doubled the seeds over 3 se
  (7.3%); a 4-node ceiling was worse again. Adding a uniform map or the
  pool's own map changed nothing.
- **The prior** is uniform over the grid.

### Why this grid: no math library in the state

Every `b_j` is `2^m` or `3 * 2^m`, so `r^b` is formed by square roots and
products alone (`r^(3/8) = sqrt(sqrt(sqrt(r^3)))`, `r^24 = (((r^3)^2)^2)^2`).
Those are correctly rounded on every platform, so at unit weights the
calibrator's state and output are the same bits on macOS, Windows and Linux
with no call to `libm`, no tolerance in the cross-OS fixture test, and no
case to argue under the math-library rule. Only a row with `eta != 1` calls
`powf` (the platform's), and then `pi` holds a libm result, which the rules
allow with an ulps tolerance beside the test.

## 4. Rows, weights, warm-up, order

**Strictly pre-target.** Within a row: the members read; the pools are
formed; the lean (fitted on rows before this one) mixes them into `p`; the
calibrator (posterior from rows before this one) maps `p` to `q`; `q` is
emitted. Only then, if the row is labelled with `w > 0`: the lean learns
`(pools, y, w)`, the calibrator learns `(s, y, w)` with the `s` it read, the
members learn. The calibrator's likelihood is of the `p` it was shown, made
with the lean as it stood before the row.

**Row weights.** The calibrator is fitted on the stream's rows at their own
weight. A member's Poisson count never reaches it: it sees one pooled read
and one label a row, as the lean does.

The exponent is `eta = min(1, w W1 / W2)`. `W2 / W1` is the weight-weighted
mean weight, so a row at the stream's typical weight counts as one row, a
lighter row as its fraction, a heavier row as one. It is scale-free
(multiply every weight by `c` and nothing moves) and equals 1 at unit
weights and on the first labelled row. A weight in rheon is an importance,
not a count of independent repeats: with the exponent `w` a row of weight 4
moves the posterior as four independent rows would, and on the weighted
stream (`e1w`: weights 0, 1/4, 1, 4) that cost the bags 0.015 to 0.017 of
log loss. `w / w_max` repaired it too; the form above was best in all 8
cases, and needs no running maximum.

**A zero-weight row** advances the members' clocks and is read and emitted
through the current posterior like any row. The calibrator learns nothing
from it: `W1`, `W2`, `N` and `pi` are untouched. The same for a row with no
class, and for a row the pool does not read (no member reads, or `x` is
unusable): no read, no learn, the wrapper's own withholding stands. A
zero-weight first row leaves the prior in place, and no sum is divided.

**`min_weight`** withholds the output and not the learning: the calibrator
learns from every labelled row the pool reads, as the lean does.

**Warm-up: none is needed, and the reason is the rule.** The request allows
"withhold or identity until identified, by a condition". A leader or an MLE
needs that, because its estimate is undefined or infinite on early rows. A
Bayes mixture has no estimate to identify: its forecast is a proper
probability from the first row, and the regret bound holds from the first
row. So there is no gate, no row count and no condition to tune.

What the first rows emit is the prior's mixture, which is not the identity:
it is the pool pulled toward uniform by the prior's mean ceiling (0.14).
That is the right thing for a pool whose members have seen a handful of
rows. Measured, log loss by row window, as built with (a) and calibrated:

| E1 | rows 0-9 | 10-29 | 30-99 | 100-299 | 300-999 | 1000-1999 |
|---|---|---|---|---|---|---|
| `oza_bag` | 4.07 -> 0.89 | 0.742 -> 0.690 | 0.557 -> 0.565 | 0.503 -> 0.510 | 0.496 -> 0.498 | 0.483 -> 0.484 |
| `lev_bag` | 4.79 -> 0.90 | 1.119 -> 0.686 | 0.607 -> 0.574 | 0.509 -> 0.506 | 0.464 -> 0.464 | 0.434 -> 0.429 |
| `oza_boost` | 5.50 -> 0.91 | 0.751 -> 0.710 | 0.575 -> 0.579 | 0.562 -> 0.533 | 0.565 -> 0.517 | 0.550 -> 0.492 |
| `bole` | 4.96 -> 0.91 | 0.779 -> 0.706 | 0.576 -> 0.577 | 0.552 -> 0.525 | 0.569 -> 0.511 | 0.574 -> 0.499 |

The first column is the exact zeros. The cost of the prior shows on
`oza_bag` in rows 30 to 300 (0.006 to 0.009) and is gone by 1,000.

**Chunk invariance.** The state moves once per labelled row, in stream
order, from that row's read alone. Nothing depends on a chunk boundary, and
the tempered pools `s` are scratch handed from the read to the learn of the
same row, never state.

**No decay, no window of its own.** The share is the calibrator's
forgetting. It takes no `halflife` and no `window_size`: it describes the
pool, whatever its members forget.

## 5. Composition with (a)

All on one chain: the scratch binary runs the branch's wrapper once and
dumps, per row, the emitted forecast (the lean of the pools), the pooled
shares, the pooled naive Bayes, and each member's own read.

**Lean then calibrate, or one joint fit?** I ran both, and a third:

- **A. Lean, then calibrate**: the calibrator on (a)'s output. The lean
  keeps learning from the uncalibrated pools, as built.
- **Joint**: one mixture over `(source, b, g)` with the two pools as
  sources, 210 maps, no lean in the path.
- **Calibrate each pool, then lean between the two calibrated forecasts.**

| E1, log loss | (a) as built | A | joint | calibrate each, then lean |
|---|---|---|---|---|
| `oza_boost` | 0.5555 | 0.4994 | 0.4996 | 0.4991 |
| `adwin_boost` | 0.5582 | 0.5030 | 0.5030 | 0.5025 |
| `bole` | 0.5739 | 0.5028 | 0.5031 | 0.5026 |
| `bole` + ADWIN | 0.5746 | 0.5060 | 0.5062 | 0.5060 |
| `oza_bag` | 0.4875 | 0.4884 | 0.4884 | 0.4884 |
| `lev_bag` | 0.4434 | 0.4403 | 0.4398 | 0.4400 |

Over 34 stream-and-wrapper cells A and the joint fit differ by at most
0.0009 either way. Calibrate-then-lean is the same to 0.0005 on E1. On the
imbalanced stream it is lower in log loss than A (by 0.005 on `adwin_boost`,
0.013 on `bole`) and under-confident again by 2.5 to 5 points, 9 and 47 of
50 seeds over 3 se: a linear mix of two calibrated forecasts is fact 3 once
more, and it would need a second calibration after it. So:
**lean, then calibrate**. It is the seam as built, half the state of the
joint fit, and it keeps the class where (a) put it.

(My earlier worry, from an approximation on two separate chains, that the
lean fitted on vote shares spoils the calibration, did not survive the
one-chain run on E1.)

**The open choice: form B, a second source.** The wrapper already forms a
third pool at no cost: `weighted_sum / total_w`, the pool of the members'
own reads, each mixed by its own lean. A calibrator over two sources, (a)'s
output and that pool (210 maps, 1,704 bytes), takes the better of the two
calibrated pools in every cell measured, to within 0.0003, and beats both
in 23 of 40:

| log loss | A | B | B - A |
|---|---|---|---|
| E1, four boosted wrappers | 0.4994 to 0.5060 | 0.4977 to 0.5059 | -0.0001 to -0.0025 |
| `e1imb` `oza_boost` / `adwin_boost` | 0.4281 / 0.4719 | 0.4229 / 0.4625 | -0.005 / -0.009 |
| `e1imb` `bole` / `bole` + ADWIN | 0.4455 / 0.4478 | 0.4240 / 0.4285 | -0.022 / -0.019 |
| `e1drift`, four boosted | 0.4459 to 0.5146 | 0.4414 to 0.5079 | -0.003 to -0.007 |
| `e1k3`, `e1k4`, four boosted | | | +0.0001 to +0.0002 |
| bags, four streams | | | +0.0001 to +0.0003 |

Why it gains: on the imbalanced stream (a)'s lean, fitted to the
uncalibrated pools, goes all the way to naive Bayes (the emitted forecast
equals the pooled naive Bayes to four digits), where the calibrated pools
want a lean near 0.66 and the members' own leans carry more than any one
lean does. That is a finding about (a) more than about calibration, and it
shows in the class too: under (a) the boosted wrappers' accuracy on `e1imb`
is 0.1 to 1.0 points below the pool of the members' own reads (`bole`
0.7999 against 0.8098, se 0.0010), while (a) gains accuracy in 24 of the 30
cells I looked at (E1: +0.2 to +0.7 points; `K = 4`: +0.5 to +1.2).

What B costs: twice the state and the per-row work, and **the class can
move**, since a mixture of two pools need not keep either's order. Measured
against (a)'s class: it moves on 0.3 to 8.3% of rows; accuracy +0.1 to +1.0
points on `e1imb`, +0.1 to +0.4 on `e1drift`, within 0.15 on E1, and -0.03
points at `K = 4` (se 0.01).

My recommendation: **ship A.** It is what was asked for, it cannot move the
class, and it meets the acceptance on E1. B is a repair of (a)'s lean on
imbalanced boosted streams done at the calibrator; whether to repair it
there, in (a), or not before the release is the coordinator's call with the
table above. If B is wanted later it is the same struct with a second
source index: nothing in A blocks it.

## 6. State, cost, the outputs it moves

**State.** `PoolCalibrator { pi: [[f64; 7]; 15], w1: f64, w2: f64, n: f64 }`:
108 `f64`, **864 bytes, independent of `K`**, of the members and of the
stream's length. Beside it today: the lean's 16 bytes and the wrapper's
64-byte header. A tree ensemble's members are megabytes, so this is not
growth of the kind the bounded-state rule sends to the user, but it is
stated here so the coordinator can judge.

- A constant `ENSEMBLE_POOL_CALIBRATOR_BYTES = 864`, added wherever
  `ENSEMBLE_POOL_LEAN_BYTES` is: `state_bytes`, `reserved_bytes`,
  `member_cap_for`, `new`.
- The field goes last in the wrapper struct with `#[serde(default)]`, as
  `pool_lean` did, and `Default` must be the uniform prior, written by hand
  (a derived default is all zeros, which is not a posterior). `serde`
  handles `[[f64; 7]; 15]` without a helper crate.
- `sound()`: every `pi` finite and positive, their sum within rounding of
  1, `w1`, `w2`, `n` finite and at least 0.
- A row whose `w^2` would carry `W2` past `f64`'s range adds nothing, the
  lean's convention.
- Schema 74 is unreleased, so the wrappers' state fixtures are regenerated,
  not given a loader. Bit identity across OSes holds at unit weights
  (section 3); a fixture with unequal weights puts a `powf` result in `pi`
  and needs its ulps tolerance stated.

**Scratch.** `15 K` `f64` for `s`, in a buffer the caller owns, as `pools`
is.

**Cost.** Per row: for each class one division, 5 square roots and 9
products, then 15 divisions to normalise; 210 multiply-adds to read; about
315 to learn. No allocation. A Rust prototype of exactly this (`cal/proto.rs`;
it reproduces the Python figures to four digits),
timed in the same loop as the branch's wrapper, ten Hoeffding trees, 4
features, `K = 2`, arm64:

| wrapper | wrapper step | calibrator, read and learn | share |
|---|---|---|---|
| `oza_bag` | 3.50 us | 0.116 us | 3.3% |
| `lev_bag` | 9.43 us | 0.122 us | 1.3% |
| `oza_boost` | 4.77 us | 0.116 us | 2.4% |
| `bole` | 5.19 us | 0.114 us | 2.2% |

The machine's 1-minute load was 28 during the run, so read the shares, not
the microseconds. Not measured: x86, `K > 2` (the work is linear in `K`),
and CI's instruction counts. The ensemble cases in `budgets.toml` will go
over by about this share; that needs a `[[raised]]` entry and a CHANGELOG
*Performance* line in the same change. If 2 to 3% is too much, the levers
are the grid (section 3 gives the price) and a read that skips maps whose
posterior is below rounding, which I did not build.

**Outputs it moves.** `pred[1..=K]` of `OnlineBoostingClassifier`, on every
row the pool reads, from the first (the prior's mixture is not the
identity). With the bags included (section 8), the same field of
`OnlineBaggingClassifier`. Not moved: `pred[0]` (decide the class on `p`
before the map, so rounding cannot move it either), `n_eff`, the
withholding, the members, the lean, every regressor.

Downstream of that field: the wrappers' goldens and state fixtures, the E1
log-loss bounds (PLAN 695's account: the boosted bounds tighten by 0.05 to
0.07), and any test that holds rheon's boosted probabilities to river's.
river does not calibrate, so those tests need the uncalibrated pool: I
suggest a config field, `calibration`, `#[serde(default)]`, on by default,
whose off value is exactly today's output. It is also the escape hatch if
a user's stream is one of section 9's cases.

**An accessor** like `pool_lean()`: `pool_calibration() -> (f64, f64)`, the
posterior means of `b` and `g`. Tests need it, and a posterior mean at the
edge of the grid is the diagnostic for risk 5.

## 7. Oracle and acceptance

No library fits an online temperature, so the oracle is split the way the
rule is: each piece a library computes is taken from the library, and only
the recursion's definition is written by hand.

1. **The maps' forecasts**, from `scipy.special.softmax(b * log p)` then
   the ceiling. It shares no arithmetic with the square-root chains. Holds
   `s` and every `l_ji` to a few ulps.
2. **The posterior with the share off** (a test-only switch, or `alpha`
   forced to 0): `pi_ji` is proportional to `exp(-L_ji)` with `L_ji` from
   `sklearn.metrics.log_loss(y, q_ji, normalize=False)`, normalised by
   `scipy.special.logsumexp`. An exact identity, to rounding. With weights:
   `sample_weight = eta_t`, the `eta_t` from numpy's cumulative sums of `w`
   and `w^2`.
3. **The posterior with the share on**: the forward filter written in the
   log domain from the definition in section 3 (`logsumexp` at every step),
   against the Rust linear-domain renormalised form. Two forms of one
   definition, sharing only the definition. (Python only; in Rust tests,
   where `cargo mutants` looks, hold the identity `-sum ln Z_t = ` the
   emitted forecasts' cumulative log loss, and the regret bound.)
4. **The regret bound, as a theorem test**: on any stream at unit weights,
   `loss(emitted) <= min_ji L_ji + ln 105 + ln T`. Run it on adversarial
   inputs too (a pool that is always wrong, exact zeros, a constant pool).
5. **The hindsight temperature**: on a stationary synthetic stream where
   the pool is a known power of the truth (draw `y` from `p^3` normalised),
   the posterior mean of `b` brackets, within one grid step, the fit of
   `statsmodels` `ConditionalLogit` on `ln p_k` (one coefficient: exactly
   the multi-class temperature MLE; in two classes scikit-learn's
   `LogisticRegression(penalty=None, fit_intercept=False)` on
   `ln p_1 - ln p_0` is the same number). This is the "LogisticRegression
   on vote log-odds at no decay" oracle, with the grid's width as its
   tolerance. `netcal` is not installed and would add nothing over these.
6. **Contract tests**: chunk invariance (1 chunk and 1,000); a zero-weight
   row, first and mid-stream, leaves the calibrator's bytes unchanged; a
   Poisson count does not enter (the calibrator's state after a run equals
   a second calibrator fed the dumped `(p, y, w)` rows); the class equals
   the uncalibrated class on every row; `calibration` off reproduces
   today's output to the bit; save, load, continue to the bit.

**Acceptance on E1** (50 seeds, rows 500 to 2000, the four boosted
wrappers, ten `nba` trees), the three the user set:

- *Confidence within 3 se of accuracy*: per seed, `z = sum(hit - conf) /
  sqrt(sum conf (1 - conf))`, the exact standard error under calibration,
  `|z| <= 3` on every seed. Measured: largest `|z|` 1.9, 1.9, 2.2, 2.7;
  uncalibrated, every seed is over 3 and the largest is 14 to 15.
- *No worse than its first member*: mean log loss over the seeds at or
  below the first member's. Measured margins -0.0071 (se 0.0019), -0.0036
  (0.0023), -0.157, -0.149.
- *Log loss no worse than the uncalibrated pool*: -0.055 to -0.071.

Two honest notes on these. Pooled over all 50 seeds (75,000 rows) the
residual under-confidence is resolvable: `z` about -3 for `oza_boost` and
`adwin_boost` (0.5 points), about -7 for the two BOLE forms (1 point). The
per-seed test passes because 1,500 rows cannot see one point. And the
first-member criterion is a regression bound on E1 with trees, not a
property of the method (section 9).

## 8. The bagged pools

**Yes, the same component, on by default**, for the bagging classifier.

First principles: fact 3 of section 1 applies to a bag unchanged. A bag is
a linear pool of forecasts that are each roughly calibrated, so it is
under-confident by its members' disagreement. Plain Oza bagging at
`lambda = 1` disagrees little; leveraging at `lambda = 6` is built to
disagree more. The measurements follow that order:

| | (a) as built | calibrated | difference (se) | seeds over 3 se, before -> after |
|---|---|---|---|---|
| E1 `oza_bag` | 0.4875 | 0.4884 | +0.0010 (0.0002) | 1 -> 0 |
| E1 `lev_bag` | 0.4434 | 0.4403 | -0.0031 (0.0010) | 13 -> 0 |
| `e1imb` `oza_bag` | 0.4151 | 0.4152 | +0.0001 | 1 -> 0 |
| `e1imb` `lev_bag` | 0.3796 | 0.3755 | -0.0041 | 11 -> 0 |
| `e1k4` `oza_bag` | 0.9856 | 0.9820 | -0.0036 | 13 -> 2 |
| `e1k4` `lev_bag` | 0.9571 | 0.9497 | -0.0074 | 27 -> 0 |
| `e1drift` `oza_bag` | 0.6186 | 0.5734 | -0.045 | 50 -> 31 |
| `e1drift` `lev_bag` | 0.4628 | 0.4359 | -0.027 | 50 -> 0 |

(`e1drift` `oza_bag` is over-confident after the concept flips, 4.8 points;
the calibrator flattens it, `b < 1`, to 2.1. The same component handles
both signs.)

Reasons to include them: the identity is on the grid, so the worst case is
the regret bound, measured at 0.001 and shrinking as `ln T / T`; it repairs
`lev_bag` and every bag past two classes; one component, one docstring, one
set of tests for all three classifiers. The reason against: it moves
`oza_bag`'s probabilities for no gain on a stationary two-class stream. If
the coordinator wants the fewest moved outputs before the release, boost
and `lev_bag` only is a defensible cut; I would not make it.

Not for the regressors: their pool is not a probability.

Not measured: `EnsembleAggregation::Median`. A median of probabilities need
not sum to 1; the map renormalises, so the calibrated forecast would sum to
1 where the pool did not. Check what the bag emits there before wiring it.

## 9. Risks, and the evidence that would change the design

1. **A residual of about one point on BOLE.** The temperature the pool
   needs keeps rising as the members learn (posterior mean 3.2 on
   `oza_boost` and 3.9 to 4.0 on BOLE at 2,000 rows, 6.5 at 6,000), and the
   share follows with a lag, on the under-confident side. Against 14 to 16
   points with (a) as built. A faster share would cut it and would be a tuned
   constant; I did not take it.
2. **"No worse than its first member" is not an invariant.** On `e1imb`,
   `adwin_boost` calibrated is 0.4719 against a first member at 0.4545
   (+0.017, se 0.005); form B halves that (+0.008). And for a stable base
   learner (`EwClass`, measured on the wrapper before (a)) even an
   in-sample isotonic map of the boosted pool does not reach the first
   member (0.5261 against 0.5041): boosting a stable learner loses on the
   vote, and no calibration of the pool returns it. The acceptance test
   should name E1 and trees.
3. **Drift.** After a concept flip the pool's temperature collapses to
   about 1 and climbs back. On `e1drift` 1 to 10 seeds of 50 exceed 3 se
   over rows 500 to 6000 (all 50 uncalibrated).
4. **More than two classes.** At `K = 3, 4` the top-label test passes (0 to
   1 seeds over 3 se) but the binned calibration error stays at 0.03 to
   0.04, and `oza_boost` at `K = 3` keeps 1.8 points. One temperature
   cannot repair a pool that is wrong class by class. *Would change the
   design*: class-wise reliability failing on real multi-class data. The
   next family is a per-class exponent (Dirichlet calibration's diagonal),
   and the mixture needs a different grid for it, since a product grid
   grows as `15^K`.
5. **The grid's edges.** A pool needing `b > 32` or a ceiling above 1/2
   (label noise above 25% in two classes) is outside it. *Would change the
   design*: a posterior mean within one node of an edge on any real stream;
   the fix is more nodes, at a linear cost.
6. **Synthetic streams only.** Everything here is E1 and its variants
   (noise 0 / 5 / 15%, imbalance, 3 and 4 classes, a sign flip, unequal
   weights, 20,000 rows). Before it lands, run the acceptance statistics on
   the repo's real classification streams. A real stream where the
   calibrated pool loses to the uncalibrated one by more than the regret
   bound would be a bug, not a tuning matter, because the bound is exact.
7. **Only `nba` trees on the branch.** The `mc`, `nb` and `EwClass` members
   were measured on the wrapper before (a) (calibration gains: `mc` pools
   0.594 -> 0.563, `nb` 0.579 -> 0.489 on `oza_boost`), not on one chain
   with (a). For members that hand no pair the lean is absent and the
   calibrator acts on the pool directly; nothing in it depends on the pair.
8. **Weights.** One weight pattern was tried. The exponent rule is argued
   from scale-freedom and the mixture bound, and measured on that one.
9. **Timing** was taken on a loaded machine, arm64 only.
10. **(a) and the calibrator pull on the same thing.** The lean is fitted
    to the Brier score of uncalibrated pools. If (a) is later changed to
    fit on calibrated pools, or to keep the members' leans, re-run section
    5; the calibrator itself does not change.

## 10. How the figures were made

- Scratch workspace outside the repo: `rheon-core`'s source copied from
  slot 3 at `a63dc1623`, plus a dump binary and a prototype binary. Nothing
  in the repo or the slot was edited.
- Stream E1: 4 features uniform on `[-1, 1]`, class `x0 x1 + 0.6 x2 - 0.3
  x3 > 0`, 5% of labels flipped, 2,000 rows, SplitMix64 seeds `618001 + s`,
  50 seeds. Variants: `e1n0`, `e1n15` (noise 0, 15%), `e1imb` (threshold
  0.45), `e1k3` (3 classes), `e1k4` (4 classes of unequal size, 3,000
  rows), `e1drift` (6,000 rows, the sign of `x2` flips at 3,000), `e1w`
  (3,000 rows, weights 0, 1/4, 1, 4 on 10 / 30 / 40 / 20% of them),
  `e1long` (20,000 rows, 10 seeds). `draw` in `cal/dump.rs` is the
  definition of each.
- Wrappers: ten members; Hoeffding trees with `grace_period = 50`,
  `delta = 1e-4`; `lev_bag` at `lambda = 6`; `bole` without and with ADWIN
  (`drift_delta = 0.002`).
- Scoring: rows 500 on (as Q5), log loss with a clip at `1e-15`; paired
  differences by seed, se over seeds; confidence is the largest emitted
  probability.
- The dumps were `f32`; the Rust prototype in `f64` gives the same E1
  figures to four digits.
- Evidence kept beside this file in `cal/`: `README.txt`, the calibrator as
  specified (`final.py`), the composition, early-row and class-movement
  drivers, the dump binary (`dump.rs`) and the Rust prototype (`proto.rs`,
  whose `PoolCalibrator` is section 3 line for line). The dumps themselves
  (5 GB) are deleted; the README gives the commands that remake them.

References: Friedman, Hastie, Tibshirani, "Additive logistic regression"
(2000); Zhu, Zou, Rosset, Hastie, "Multi-class AdaBoost" (2009);
Niculescu-Mizil, Caruana, "Obtaining calibrated probabilities from
boosting" (2005); Ranjan, Gneiting, "Combining probability forecasts"
(2010); Guo, Pleiss, Sun, Weinberger, "On calibration of modern neural
networks" (2017); Kull, Silva Filho, Flach, "Beta calibration" (2017);
Herbster, Warmuth, "Tracking the best expert" (1998).
