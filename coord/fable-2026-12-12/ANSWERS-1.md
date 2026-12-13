<!-- kind: record -->
# ANSWERS-1 (Fable, 2026-12-12): glm's gate, its dispersion (Q2, revised in Q6), the trees' leaf intervals, the leaf prior, the ensembles' pool

Analysis only. Read from `.claude/slots/5` (branch `wave-1212`, working tree as it stood) and
`DELEGATION-2026-12-11.md` §6.1, §6.4, §6.5 and Appendices A and B. No source file was edited and,
for Q1 to Q4, nothing in the repo was built or run (Q5, Q6 and Q7, added later, each ran a scratch
copy of `rheon-core` outside the repo; they say so). Each claim is marked:

- *read*: from the code or the record;
- *sim*: from a standalone numpy/scipy check, `ANSWERS-1-checks.py` beside this file (it imports
  nothing from the repo, so it checks the arithmetic, not the code);
- *verify*: needs one run against the code before it is relied on.
- *run* (Q5 to Q7): from a run of the scratch copy or of river, logs in `q5/`, `q6/` and `q7/`.

Short form:

| | Answer | Kind |
|---|---|---|
| Q1 | Withholding is right. Two defects found beside it: the reading depends on the feature's units while its spread is 0, and `rho q` is wrong under decay in the directions the penalty holds. | principle |
| Q2 | Yes, an estimated dispersion, Pearson's, in recursive-residual form, decayed as the fit is, its own uncertainty carried by `nu/(nu-2)`. `c^2 = 1` confirmed. | principle; `c^2` as a setting is taste |
| Q3 | Default `"conformal"`. `"quantile"` as built has no finite-sample rule and needs one whichever is the default. Keep the read free of the row's weight; put `sum w^2 / sum w` where the mean weight is. "Exact" is claimable only at equal weights under exchangeability. Bank-level local scale is worth building, after the release, without the fallback in the proposed diff. | principle; between a repaired `"quantile"` and `"conformal"`, taste and cost |
| Q4 | Keep `"laplace"` as the default: that is cost, not principle. Principle favours `"two_part"`. Odds 1.0. | cost; odds by principle |
| Q5 | Neither a different default leaf nor a weight-aware lean. `lev_bag`'s gap is the split bound's honest count (0.030 of 0.035), not the leaf; `bole`'s is the pool. Fit the lean at the pool, on stream rows; calibrate a boosted pool or call it a vote share. Test: parity with river under river's rule on `nb` / `mc` leaves within 3 paired se; the pool's Brier bound against the better pure pool; the rest as named regression bounds. Measured (*run*), see Q5. | principle; when to build it is cost |
| Q6 | Revises Q2. Pearson's recursive estimate is low at the start (a skewed mean) and 2 to 3.5 times high after it (the fit's error enters `1 + 2 phi` times what `1 + h` allows); no bound on it repairs both. Read the family's estimate from the unit deviance at a 95% chi-square bound, over a floor of Pearson's sums from the precise rows. A far target's withholding is the gate seeing a damaged fit: keep it. As built is not less safe than `phi = 1`, but withholds a third of the servable rows at the start at cv 2; the fix widens the state, so before the release if it can be. Measured (*run*), see Q6. | principle; the bound's confidence is taste; when to build it is cost |
| Q7 | The first bin's shortfall is the bound's, not the cube's and not `s^2`'s: under a count of 10 it misses at twice its stated rate (12.2% for 5%), because rows whose variance is mostly the fit's own error enter the sums as whole rows. Weigh a row by `1/(1 + h)` in the family's sums (no state): coverage 0.9% to 1.4%, first bin 1.03 for 2.01, two points of availability. Tweedie: start the sums at the first positive target. As built is safe to ship. Test: coverage at most `1 - c` in every bin; first bin at most 1.5. Measured (*run*), see Q7. | principle; the confidence is taste |

---

## Q1. glm: is withholding the flat feature's first move right?

**Answer: yes.** A row at `x = 100` after 25 rows at `x = 3` asks the fit for something no row has
shown it, and the number it would serve (the level, as if the feature did nothing) is an assumption,
not an estimate.

**Reasoning.**

1. *Estimability.* A linear function `c'beta` is estimable from the rows only if `c` lies in their
   row space. The rows span `(1, x0, 3)`; the query is `(1, x0, 100)`. The part of it outside the row
   space, `97 e_2`, is answered by the penalty alone. This is the rule `ewridge` already follows
   (Q6), and the one `glm.rs` states for itself: a fit is determined where the standard error of
   `eta` is small in `eta`'s own units.
2. *Which variance.* `A G A` reads 0 in that direction: there is no sampling variance in a
   coefficient the rows never touched. That is true and beside the point, since the error there is
   bias of unknown size. `A` is the error averaged over the prior the penalty states, and the
   delegated calibration settles it (mse/`A` = 1.024, mse/`A G A` = 5.264, *read* §6.1).
3. *What is lost.* One row a first move, longer where events are rare: after the move is learned the
   reading at that point is about `1 / (w W)`, so a Poisson of mean 3 is served on the next row and
   one of mean 0.05 after about 20 rows there. That is the right count. One Poisson row of mean 0.05
   says almost nothing about the rate.
4. *2.1.0.* A 2.1.0 state has `standardize = None` and is untouched. A new spec's default already
   differs from 2.1.0's fit (the penalty's form, PLAN 607); the gate is part of that one change, not
   a second one.

**Two defects beside it.** Both are in unreleased code, and both make the answer above hold less
cleanly than it should.

*(a) While a feature's spread is 0, the reading depends on its units.* `penalty_of` falls back to
`R` in raw units (*read*, `glm.rs` 1453-1459), so the reading is exactly
`s^2 = s^2_data + (dx)^2 / R` (*sim*: 9409.02 at 100, 0.274 at 3.5). The same rows with the feature
in other units read differently: 3 -> 3.5 is served, and withheld with the feature multiplied by 10
(25.02); 3 -> 100 is served with it divided by 100 (0.965). The docstring promises that `x` and
`1000 x` predict the same. It is also not monotone in what the model knows (*sim*, an indicator's
sightings at `R = 1.5`, `W = 0.05`): 0.77 at the first sighting, served; 17.4 at the second,
withheld. The first sighting is the least identified row of all.

The principled reading is the limit of the standardized penalty itself. With a spread `v > 0` the
penalty is `R v`, and a move `dx` reads `(dx)^2 / (R v)`, which goes to infinity as `v -> 0`. So:
**a feature with no spread over the target's rows has no scale, and a row that departs from its one
value is not identified, whatever `R`.** A row at that value is unaffected (`dx = 0`). This changes
only the gate's read; the fit's penalty can keep its fallback, which the next learned row replaces.

*(b) Under decay, `rho q` is not the `A` form.* With decayed weights the estimator's error is
`A (rho G + P) A = rho q + (1 - rho) sum_i P_i a_i^2`, `a = A x~` (the agent's own note, §6.1 item
6; derivation: the score's covariance is `rho G`, the prior-averaged squared bias is `A P A`). The
code reads `rho q` alone, which multiplies the prior's share by `rho` as well. *Sim* (linear case,
prior-drawn `beta`, `R = 20`, half-life 40): mse / `rho q` = 1.18, mse / exact = 0.99; after 20
half-lives with no rows, mse 0.215, `rho q` 0.0089, exact 0.210. So the gate opens as data are
forgotten, which is backwards, and in Q1's own case under decay it reads `rho 97^2 / R` where the
prior variance is `97^2 / R`. The exact form costs one backward substitution on the factor already
in hand, and only where `rho < 1`. As far as §6.1 states them, the calibration that chose `A` drew
`beta` from the prior with no half-life named, and the run under a half-life used a fixed `beta`,
which cannot see this term.

**What would change the answer.** A calibration in which the realised error of `eta^` on first-move
rows is far below the reading, which would mean the stream's flat features really do nothing. The
model cannot know that; a user who does can say so with a larger `ridge` (the prior it states) or
`standardize = False`.

**For the docs.** Say what the user does. In particular, indicator columns under
`standardize = True` get a penalty of `R p (1 - p)`, nearly none for a rare level, so a level's
first rows are fitted almost unshrunk and are withheld until about `1 / W` rows carry it (about 50
at a 2% event rate). That is the gate protecting the user from a known weakness of standardizing
indicators; the remedy is `standardize = False` for such columns' models.

**Tests.**
- Kept: served at the seen value; withheld at the first move; served after it is learned.
- Units (fails today, *verify*): the flat feature multiplied by `1e-3`, 1 and `1e3`, moves of
  3 -> 3.5 and 3 -> 100: one decision in all six.
- Monotone (fails today at `R = 1.5`, *verify*): an indicator's first sighting is never served on a
  row before a later sighting of it is withheld.
- Decay: the prior-drawn calibration under a half-life, and a query after a long run of null-target
  rows: the reading does not fall while no row teaches.

---

## Q2. glm: the dispersion in the gate, and `c^2`

### The dispersion

**Answer: yes, estimate it for the Gamma and the Tweedie.** `phi = 1` there is the same defect Q8
found in 691's constant, a limit whose meaning moves with the stream.

**Reasoning.**
- `s^2 = phi rho q` is the variance. With `phi = 1` a Gamma of CV 2 passes rows whose true variance
  is 4 (the mean off by 7.4 on average, Appendix A's last row), and a Gamma of CV 0.5 withholds rows
  four times better known than the limit asks.
- For the Tweedie it is worse than a convention: `W = mu^(2-p)`, so a target in other units scales
  `q` by `c^(p-2)` and only `phi q` is free of the units. At `p = 1.5`, amounts in cents read 10
  times smaller than the same amounts in dollars. The gate's decision depends on the currency
  (*verify*: 691's target-scale test, run on the Tweedie).
- The Poisson and the binomial stay at 1. That is the family the user named; the level and the refit
  already read it so.

**Pearson, not the deviance.** (Superseded by Q6, after the worker's calibration: the family's
estimate from the unit deviance at an upper bound, with Pearson's as a floor. The reasons below hold
for the long run and for a wrong shape, which is the floor's job; they do not hold at the start.)
- What the variance needs is the second moment `E (y - mu)^2 / V(mu)`. Pearson's statistic estimates
  exactly that under the mean-variance assumption alone. The mean deviance estimates it only when
  the family is exactly right, and is biased even then: for the Gamma it is `2 (ln nu - psi(nu))`,
  `nu = 1/phi`, which is 0.260 at `phi` = 0.25, 1.154 at 1 and 5.68 at 4 (*sim*).
- It is what the model already uses in both other places (`level.rs`; the refit's
  `pearson / (w_sum - edf)`, `glm.rs` 2680-2684, *read*), and it is statsmodels' default `scale`, so
  the oracle is direct.
- It needs no new libm call (`V = mu^2 / W` for the log link).
- Its cost: heavy tails. `Var(r^2) / phi^2` is `2 + 6 phi` for the Gamma against 2 for a Gaussian,
  and one outlier raises it. That errs toward withholding, and under decay it passes.

**The form: recursive residuals.** A prequential residual carries the fit's own error:
`Var(y - mu^) = phi V (1 + h)`, `h = W rho q` the leverage `glm` now computes for
`max_error_inflation`. So accumulate

```text
r~^2 = (y - mu^)^2 / (V(mu^) (1 + h))          S <- lam S + w r~^2,   phi^ = S / W_S
```

over the rows scored with a finite prediction. In the Gaussian linear model this is exact (the
squared recursive residuals sum to the residual sum of squares, Brown, Durbin and Evans 1975). Under
a nonlinear link it is first order, and what is left over reads high while the fit is poor: for the
Gamma the plain form's excess is about `(1 + 2 phi) s^2` where first order says `s^2`. The table's
`P:` columns are the plain form: at the Gamma's CV of 1, where `phi` is truly 1, it withholds 45
rows where the truth withholds 9.7, and that gap is this bias. At the refit's commit, seed `S` from
the refit's own Pearson statistic, as `G` and `beta` are handed over.

**Decay.** On the fit's own clock, `lam` to the first power, as `w_target` decays: the dispersion of
the rows the fit is of. A separate half-life would be a second setting with no reason behind it.
A zero-weight row and a null target add nothing.

**Before it is identified.** No row count and no new constant: carry the estimate's own uncertainty.
With `nu` the Kish count of the rows in `S`, the error of `eta^` with `phi` integrated out is a
Student's t, whose variance is

```text
s^2(x) = phi^ rho q(x) nu / (nu - 2)           not finite at nu <= 2: withheld, not_identified
```

This is `E[phi | rows] rho q`, the same statistic as before with nothing added but what the rows
do not yet say. The level's upper bound with its 5% spent over doublings is the right tool for the
level, a commit made once on the first passing look; a row's gate is made again on every row and
needs no such spending.

One known limit: `nu / (nu - 2)` is exact for Gaussian residuals and too small for heavier ones.
The family states its own kurtosis, so the refinement is `nu' = nu / (1 + gamma_2 / 2)`, with
`gamma_2 = 6 phi` for the Gamma (`nu' = nu / (1 + 3 phi)`) and `p (2p - 1) phi mu^(p-2)` for the
Tweedie. Adopt it only if the calibration below shows the start under-reading.

**State.** 8 B a target for `S`; 16 B if it keeps its own weight `W_S` so that the rows before the
first prediction do not bias it. Either is far inside the bounded-state rule. Schema 74 is
unreleased, so it is a regenerated fixture now and a loader after the release: this is the cheap
moment.

**Not bundled.** The second-order term for the Gamma and the Tweedie moves the fit, needs its own
oracle, and is a separate decision.

**What would change it.** Tweedie data with rare large amounts where `phi^`'s jumps make rows
alternate between served and withheld near the limit: then a bounded-influence estimate. Measure the
share of withheld rows that follow a jump in `phi^`.

**Tests.**
- statsmodels: on a long stream, `phi^` against `GLM(...).fit(scale="X2").scale`.
- Exactness: identity-link analogue, `S` against the residual sum of squares
  (`statsmodels.stats.diagnostic.recursive_olsresiduals` as the second opinion).
- Units: a Tweedie target multiplied by 100 withholds the same rows.
- Calibration at the start: realised mse of `eta^` on served rows against the mean reading, for the
  Gamma at CV 0.5, 1 and 2 and the Tweedie, binned by `nu`.
- Both sides of `nu = 2`.

### `c^2`

**Answer: 1 is right.** Not 1/4, not 1/16.

**Reasoning.**
1. *What the gate is for.* It withholds a prediction that carries no information, which is where
   first order has failed: past `s^2 = 1` the mean's expectation is off by 1.65 and its RMS relative
   error is 2.3. A demand for precision (26% at 1/16, 62% at 1/4) is the user's to make, not the
   model's.
2. *A gate for "not yet identified" must pass.* The table shows 1/16 and 1/4 do not: at a half-life
   of 200 they withhold 96.7% and 27.3% of a Poisson of mean 0.05, and 100% and 77.5% of a binomial
   at 0.02, for good. The arithmetic agrees: the Kish count is 577, so `s^2` is about
   `(1 + chi2_5) / (577 W)`, typically 0.21 for that Poisson. Twenty-nine effective events cannot
   fix six coefficients to 25%. That is a true statement about the configuration, and the remedy (a
   longer half-life, fewer features) is the user's; a gate that nulls nearly every row is the wrong
   way to say it.
3. *Why it need not equal the model's 1/16.* The three uses of 1/16 are commits: the refit drops its
   buffer, the level folds its rows in at one weight, the second-order term enters the state. An
   error there stays in `G`. A served row leaves nothing behind, since the row is learned either
   way. Different losses, different limits.
4. *It hardly matters where information is plentiful.* A Poisson of mean 3: 39, 14.7 and 7.3 rows of
   10,000 at the three limits.

**Two things that go with it.**
- *The limit is private.* Appendix A's complaint about 691 still holds: no setting, no emitted
  value. `sarima` has `max_se`. A `glm` setting of the same kind, default 1, with the standard error
  of `eta` as an output, turns the precision question into the user's own. This is taste (API
  surface); I would add it.
- *The noise gate is its pair, and it is off.* `s^2 <= 1` alone admits a row whose fit error is far
  above the row's noise wherever noise is small: a Poisson of mean 100 at `s^2 = 0.9` has an error
  inflation near 10, and a Gamma of CV 0.1 passes leverage up to 100. `ewridge` catches these at its
  default `sqrt(2)`; `glm`'s `max_error_inflation` defaults to `inf` (*read* §6.1). With `phi^` in
  the gate this matters more. Today, at `phi = 1`, the Gamma's gate `rho q <= 1` happens to be the
  leverage gate `h <= 1` (its `W` is 1); with `phi^` it becomes `h <= 1 / phi^`, rightly looser on
  `eta`'s scale and no longer a bound against the row's noise. Principle says
  the two gates are one design. The default is the user's, on a measured share: the same table at
  `sqrt(2)`.

**What would change it.** The calibrations ran at `s^2` of 0.007 to 0.19, far from the limit. The
curvature frozen in `G` is least trustworthy where `s^2` is near 1. If, among rows with a reading in
[0.5, 1], the realised mse of `eta^` is well above the reading (2 times, say), then 1 is nominal
only and the limit must come down to where the reading is honest.

**Tests.** That calibration, binned by reading, extended tier. Both sides of the limit along a ray,
as now. And rerun the withholding table after `phi^`, defect (a) and defect (b) land, before any
number goes into a doc.

---

## Q3. Trees: leaf intervals

### The default

**Answer: `"conformal"`.** The setting is itself opt-in, and a user who writes `leaf_interval=0.9`
has asked for 0.9.

**Reasoning.**
1. *`"quantile"` as built cannot deliver its coverage.* It reads plain empirical quantiles
   (`LeafQuantiles::interval`, `leaf_linear.rs` 1241-1263, *read*) from a sketch that starts empty at
   every split (`hoeffding_tree_regressor.rs` 998-1000, *read*). An interval between the order
   statistics `ceil(0.05 n)` and `ceil(0.95 n)` of `n` exchangeable residuals covers the next one
   with probability `(k_hi - k_lo) / (n + 1)`: 0 at `n = 1`, where a zero-width interval is emitted;
   0.67 at 5; 0.82 at 10; 0.891 at 100; 0.897 at 300 (*sim*). The measured 0.885-0.888 is that
   arithmetic over leaves of a few hundred rows, not noise (20 seeds, standard error about 0.15
   points). The ridge leaves' 0.905 is the same shortfall offset by residuals that shrink as the
   leaf learns.
2. *Memory.* Each leaf reserves about 2.6 KB for its sketch against `max_state_bytes`
   (`leaf_extra_bytes`, *read*). An active leaf's observers reserve `k (2 + 48 * 32)` B, so the
   sketch adds about 85% a leaf at `k = 2` and 17% at `k = 10`: the tree stops growing sooner for
   having intervals. The window is 16 KB a tree whatever its size.
3. *Splits.* The pooled window carries through a split and a child's scale is seeded from its side's
   statistics. A child's sketch starts over.
4. *High coverage.* Pooled scores need `1/alpha - 1` of them in all. A leaf alone needs
   `2/alpha - 1` of its own: 199 at 99%, about a whole `grace_period`.
5. *Measured.* The 20-seed mean's miss from nominal by side (mean leaves): +0.8 and -0.7 points
   against -2.0 and -1.1.

**What `"quantile"` keeps, honestly.** Each leaf's own shape and skew, and steadier coverage by
side when a leaf's scale is contaminated (seed 21: 0.875 / 0.887 against 0.964 / 0.844). The second
is real: the pooled form is valid over all rows, and by side only as far as leaves differ in scale
alone.

**Repair `"quantile"` whichever is the default.** Read the leaf's bounds at the conformal ranks,
`floor((n + 1) alpha / 2)` below and `ceil((n + 1)(1 - alpha/2))` above, and withhold until both
exist (`n >= 2/alpha - 1`, the Kish count under weights). That is class-conditional conformal with
the leaf as the class (Vovk's Mondrian form), valid for each leaf by itself, and it is the rule the
library asks for: a statistic valid at every sample size, no row count chosen. The sketch needs its
own count, since the leaf's statistics are seeded at the split and the sketch is not.

**Taste and cost.** With `"quantile"` repaired, the choice between the two is between coverage held
leaf by leaf with each leaf's shape, and coverage held overall with less state and no restarts. I
would still default to `"conformal"` for reasons 2 to 4. Skew is cheap to add to it: keep the score
signed and read two tails, as the bank's `conformal_symmetric=False` does, at no more state.

**What would change it.** The table rerun with `"quantile"` repaired: if it holds 0.90 within half a
point on both sides, at an acceptable share withheld and leaf count reached, the default becomes
taste alone. And a skewed-noise stream: if the symmetric form's misses fall more than about 2 to 1
on one tail, signed scores come first.

**Tests.** The 20-seed table as an extended test (overall within 1 point, each side's mean within
2). For `"quantile"`: 18 residuals withheld and 19 served at 0.90; no interval of zero width, ever.
A lognormal-noise stream reporting each tail's share of misses.

### The weighted form

**Is Tibshirani et al.'s form, with the test row's own weight, the right one?** It is right for one
claim and under one condition. Their weights are likelihood ratios `dP~/dP`, known before the
prediction, and the guarantee is coverage under `P~`. Counted over a stream drawn from `P`, that is
coverage counted by weight, `E[w 1{covered}] / E[w]`, which is the library's convention (the bank's
recursion holds "the miscoverage weighted by `w / w_bar`", `conformal.rs`, *read*). So for
weight-counted coverage, with the row's weight read at prediction, own weight is exact.

**But keep the read free of the row's weight.** No other prediction here reads it, `predict(x)` has
no weight to pass, and a row of weight 0 (a row to be scored) would get the narrowest interval.
That invariant is worth more than an exactness of order one row's share of the window.

**The mean weight is the wrong weight-free stand-in, though.** Under weight-counted coverage a
counted row's expected weight is `sum w^2 / sum w`, not the mean. With it the correction becomes one
Kish row: read the weighted quantile at level `coverage (1 + 1/n_kish)` and withhold while
`coverage (n_kish + 1) > n_kish`. Today the withholding counts entries, so a window of 1,000 scores
with one row holding most of the weight passes as 1,000. At equal weights nothing moves. This is a
reasoned plug-in, not a theorem. *Sim*, nominal 0.90, lognormal weights, weight-counted coverage:

| window, weights | own | mean | `sum w^2 / sum w` |
|---|---|---|---|
| 50, independent of the scores | 0.924 | 0.899 | 0.925 |
| 50, heavier rows score higher | 0.937 | 0.885 | 0.905 |
| 1,000, either | 0.896-0.897 | 0.894-0.895 | 0.895-0.897 |

(Standard errors about 0.002 at 50 and 0.004 at 1,000, so every 1,000-row cell is within noise of
0.90.) So at the default window it is
immaterial in practice; it decides what may be claimed, and it matters for a short window.

**Is "exact finite-sample coverage" claimable under decay or unequal weights?**
- *Equal weights, exchangeable scores:* yes, at least `coverage`, and under `coverage + 1/(n+1)`
  without ties. A sliding window does not spoil it.
- *An online model:* the scores are not exchangeable, since the tree learns and splits between
  them. The module docs say so. §6.4's "exact finite-sample distribution-free coverage
  (0.900-0.904)" does not: the numbers support "near nominal", and no reader-facing text should say
  "exact" or "guaranteed" without the condition.
- *Unequal weights, own weight:* exact for weight-counted coverage, as above.
- *Unequal weights, any weight-free mass:* not exact. The shortfall is bounded by the gap between
  the two masses at infinity, at most about the largest weight's share of the window.
- *Decay:* the theorem is Barber, Candès, Ramdas and Tibshirani (2023): fixed weights at most the
  test row's, which stands at age 0 with the undecayed weight, and coverage at least `1 - alpha`
  less a drift term. Under exchangeability that term is 0. Decay buys a smaller drift term for a
  noisier quantile; it adds no exactness. (`push_decayed` has no caller outside tests, *read*; if it
  is wired, the test mass is the newest row's weight, not a mean.)
- *What does survive an online model:* the bank's tracked quantile, whose long-run bound holds for
  every sequence of scores. That is the right kind of guarantee for a stream, and the leaf path does
  not have it.

**Test.** The simulation above in the Rust tests at windows of 50 and 1,000, with numpy's weighted
quantile as the second opinion; a window dominated by one weight is withheld.

### Bank-level `conformal_scale="local"`

**Worth it: yes, and it is the better home; build it after the release.**

**Reasoning.**
- The bank's conformal already is a normalized tracker: it follows a multiplier of `sigma`, and its
  bound holds "for every sequence of scores". So it holds for any positive scale known before the
  target. Swapping the slot's global `sigma` for the model's local scale changes no part of the
  guarantee and fixes what the table shows for the global form (0.993 quiet, 0.806 noisy).
- It brings what the leaf path lacks: the long-run bound, the delay-aware step, asymmetric bounds,
  `coverage_*` / `width_*` / `winkler_*`, and a few numbers a slot where the window is 16 KB.
- The trait method is general, not a tree feature: `glm`'s `sqrt(phi V(mu^))`, `kalman`'s and
  `garch`'s predictive spread, and `ewridge`'s `sigma sqrt(1 + h)` are all local scales. That is the
  studentized form of conformal for every model.
- It is also the only form calibrated to the prediction that was served under a label delay. The
  leaf paths score `y - pred_pre` with the tree as it stands at learn time
  (`hoeffding_tree_regressor.rs` 821-841, *read*). Under `embargo` or `label_clock` that tree has
  learned rows the served prediction had not, so both leaf kinds are calibrated on an easier
  problem. No refusal was found (*verify*). On overlapping labels this is optimistic.

**Is the design sound?** Yes, on four conditions, one of which the proposed diff breaks.
1. The scale is read at prediction and is the one the score is divided by at the update. Under a
   label delay the tree has moved on by then, so a held row carries its own scale (8 B a held row
   and target), as `sigma` is now read by row time.
2. **No fallback to the global `sigma`.** The diff uses the local scale when the model returns one
   and the global one otherwise. That mixes two units in one multiplier: in the example, 0.05
   against about 0.35. A row with no local scale is shown no interval and steps nothing, as a row
   with no usable `sigma` is today.
3. Validity is per target. One `bool` for the row lets one target's young leaf send every target to
   the fallback. Return NaN in the slot.
4. Coverage by side still rests on the leaves differing in scale alone. A non-robust scale is the
   weak point (seed 21), here as in the leaf path.

**Acceptance test.** The two-noise table for the bank's form: overall within 1 point and each side's
20-seed mean within 2, at `embargo = 0` and at an embargo; then a stream with overlapping labels,
where the leaf path should under-cover and the bank's should not.

**On §6.4's names.** If the bank-level form is the plan, do not ship a second spelling of it. Decide
`conformal_scale` now, even though it is built later, so that `leaf_interval_kind` does not have to
be renamed after a release.

---

## Q4. Trees: the naive Bayes leaf prior

**Answer: keep `"laplace"` as the default and `"two_part"` opt-in. That is a decision on cost.
Principle points the other way, and the record should say so.**

**What principle says.**
- A classifier's posterior should not move when a column carrying nothing about the class is added.
  Under independent priors by class it does: each class's rate is shrunk toward 1/2 by its own
  count, so on a sparse column the rare class's estimate sits above the majority's and every zero
  counts against it. At 10 rows of the rare class and none firing, the ratio is `(11/12) / 0.99` =
  0.926 a column, `4.5e-4` over 100 columns. That is Appendix B's drift (2.37 to 7.34), and it is
  structural.
- The two-part prior gives the hypothesis "this column does not separate this class" a share of the
  prior. It is Bayesian model averaging over which features matter, which naive Bayes admits in
  closed form (Dash and Cooper 2002), not an ad hoc fix. It is bit-identical on dense streams and
  under all-zero columns, and nearly flat under noise ones (*read* §6.5).
- Its downside is bounded and Laplace's is not. The slab is Laplace's own marginal, so the mixture's
  cumulative code length is at most Laplace's plus `ln(1 + odds)`: 0.69 nats at odds 1, once for
  each leaf, feature and class. (A sketch: the pooled rate is plugged in, and this is the feature's
  likelihood, not the class's log loss.) It fits what was measured: Phishing's +0.0046 nats a row
  over 1,250 rows is 5.8 nats in all, a few such charges over 9 features. Laplace's cost is about
  `(1/2) ln n_c` for every irrelevant column and class, and it lands on the rare class.
- My earlier prediction in Appendix B was half wrong, and the trial shows why: a single pooled Beta
  puts its mass at 0 and pays `ln(2q / (n + 2))` at a class's first firing. The two-part prior keeps
  the uniform slab for a real difference, which is what the single Beta lacked.

**What cost says.**
- 2.3 to 5.4 times the row cost wherever a feature has both zeros and nonzeros, on top of the
  hurdle's own 1.4 to 1.9. A default pays that on every sparse stream.
- The gain under the default leaf is small outside wide, noisy streams: -0.003 to -0.007 nats on
  `zipf_onehot` and `ImageSegments`, -0.018 at 100 noise columns, +0.005 on Phishing. The Brier
  mixture already insures against a bad naive Bayes (pure naive Bayes gains -0.053 where the
  default leaf gains -0.018).
- Laplace has library oracles (scikit-learn's `BernoulliNB`, river). The two-part prior has
  `betaln` and a definition written by hand.
- Compatibility does not enter: the hurdle and both priors are unreleased.

**What would flip the default.**
1. The row cost within about 1.2 times on sparse streams. Most of it is `ln B` recomputed for each
   row; `ln m_1` moves only when that class learns a row at that leaf, so it can be kept and
   stepped by `B(a + 1, b) = B(a, b) a / (a + b)` at unit weights. Under unequal weights the
   effective counts rescale with the class's mean weight, and it is a recompute.
2. The bounded-cost prediction holding on a long stream with no noise columns: the cumulative excess
   over Laplace stops growing between splits.

**`nb_prior_odds`: 1.0.** Between 0.5 and 1.0 the sweep moves by at most 0.0023 nats, in both
directions, so the data do not choose. Then the value with a reason wins: 1.0 is indifference
between the two hypotheses; 0.5 is a fit to Phishing. The sweep says something more useful: each
stream's best odds follows its share of irrelevant columns (Phishing best near 0.1, `zipf_onehot`
at 0.5 to 1, 100 noise columns at 2, `ImageSegments` at 10). No constant is right. The principled
refinement is to learn that share at the leaf (the multiplicity adjustment of Scott and Berger
2010), which would remove the charge on both kinds of stream. It costs more per row and is not for
now.

**Tests.**
- The bound: on a 20,000-row informative stream with no noise columns, the two-part prior's
  cumulative log loss less Laplace's at 20,000 rows is within a stated margin of its value at 5,000.
- The invariance: rare-class log score against the count of noise columns, a slope for each prior,
  the two-part one held under a ceiling (the existing 0.8 against 3.0 nats is this test).
- Both extremes of the odds, as now.

---

## Q5. Ensembles on E1: the lean, the pool, and the test

Added after Q1 to Q4, from the merge review. Unlike the rest of this file it rests on runs: a scratch
copy of slot 5's `rheon-core` (at `3ab546532`) with environment switches, river 0.26.1 on the same
streams, and paired differences by stream. Everything is in `q5/` beside this file (`README.txt`
lists it); the slot's sources were not edited. *run* marks a figure from those runs. All figures are
E1, 50 seeds, log loss over rows 500 to 2000, and the unmodified copy reproduces the review's own
(0.4524, 0.6145, 0.4433, 0.6009, 0.4284, 0.5933, Brier 0.2111 / 0.2048 / 0.2025).

**Answer: neither of the two proposals. The leaf is doing its job; the two gaps have two other causes.**

1. **`lev_bag` is the split bound's count, not the leaf.** Of the 0.0352 over river, 0.030 goes when
   the bound's `n` alone is put back to river's (the leaf's whole weight, the part inherited from
   its parent included) and everything else of the pre-prune is kept. That count is what 606 and
   review 584 M20-7 corrected on purpose. Nothing to fix; the test compares unlike things.
2. **`bole` is the pool.** The members' leaves are each fitted to their own member's score, the
   stream scores the pooled forecast, and nothing fits that. The principled fix is to fit at the
   pool, on stream rows at their own weights: the lean belongs to the wrapper, and a boosted pool
   needs calibrating or should not be called a probability.
3. **The heavy-row mechanism is measured: nothing in the bags, part of `bole`.** Counting a
   replicated row once in the lean moves `lev_bag` by -0.0001 and `oza_bag` by -0.0001 (paired se
   0.0001 each), `oza_boost` by +0.0023 (0.0009, worse) and `bole` by -0.0127 (0.0016), where the
   chain puts weights in the hundreds on rows every earlier member missed. Fitting the lean at the
   pool removes it whole (`bole` 0.5931 against 0.6018), so it needs no fix of its own.

### What the runs show

Log loss by leaf (`mc` majority, `nb` naive Bayes, `nba` adaptive), *run*:

| wrapper | leaf | river | rheon, river's rule | rheon, default |
|---|---|---|---|---|
| single tree | mc / nb / nba | 0.5730 / 0.4954 / 0.5133 | 0.5730 / 0.4954 / 0.5133 | 0.5740 / 0.4915 / 0.4923 |
| `oza_bag` | mc / nb / nba | 0.5549 / 0.4852 / 0.4932 | 0.5577 / 0.4860 / 0.5020 | 0.5634 / 0.4874 / 0.4940 |
| `lev_bag` | mc / nb / nba | 0.4497 / 0.4214 / 0.4172 | 0.4499 / 0.4215 / 0.4284 | 0.4806 / 0.4433 / 0.4524 |
| `oza_boost` | mc / nb / nba | 0.6063 / 0.5799 / 0.5835 | 0.5901 / 0.5781 / 0.5758 | 0.5942 / 0.5794 / 0.5751 |
| `bole` | mc / nb / nba | 0.5944 / 0.6096 / 0.6082 | 0.5931 / 0.6011 / 0.5933 | 0.5960 / 0.6009 / 0.6145 |

Leaves a member at the end: `lev_bag` 28.1 (river), 27.8 (river's rule), 15.8 (default); every other
wrapper 1.5 to 2.9 in all three.

**`lev_bag`, taken apart** (*run*; differences are paired by stream, se in brackets):

| step | log loss | change |
|---|---|---|
| default | 0.4524 | |
| the bound's `n` = the leaf's whole weight, nothing else changed | 0.4228, 27.9 leaves | -0.0296 (0.0023) |
| then `nb` leaves in place of adaptive | 0.4116 | river's `nb`: 0.4214 |
| the lean's sums count a replicated row once | 0.4523 | -0.0001 (0.0001) |
| default, `nb` leaves | 0.4433 | -0.0090 (0.0006) |
| default at `delta = 0.01` | 0.4190, 36.0 leaves | river +0.0018 (0.0032) |

- Under the pre-prune a child's bound counts the rows its own observers saw, so a new leaf starts at
  0. River's counts the weight the child inherited, which its observers never saw, so river's
  children pass the bound and the tie threshold sooner. E1's `x0 * x1` term has no marginal signal:
  a tree finds it only by a tie-break split, and more such splits in 2000 rows is the whole of
  river's lead. The honest count at a looser `delta` gets the same place: 0.4190 at 0.01, 0.4030 at
  0.05, 0.3885 at 0.2, while the single tree goes the other way (0.4923, 0.5029, 0.5375, 0.5668),
  which is the usual reason bagged trees are grown deeper than a single one.
- River's own `nba` figure is not a clean target either. River feeds a replicated row as `k`
  separate `learn_one` calls, and its adaptive leaf scores copies 2 to `k` after copy 1 was learned
  (*read*: `LeafNaiveBayesAdaptive.learn_one`, `BaggingClassifier.learn_one`). rheon scores the row
  once, before learning it (hard rule 2). With `nb` and `mc` leaves the two libraries agree under
  river's rule to +0.0000 (0.0024) and +0.0002 (0.0022) on `lev_bag`; with `nba` they differ by
  +0.0113 (0.0025), and by +0.0088 (0.0009) on `oza_bag`.

**The pool** (default pre-prune, *run*):

| | `mc` pool | `nb` pool | member lean (as it stands) | row once | one lean for the pool | as it stands + temperature | pool confidence / accuracy | a member's own log loss, `nb` / `nba` |
|---|---|---|---|---|---|---|---|---|
| `oza_bag` | 0.5634 | 0.4874 | 0.4940 | 0.4939 | 0.4875 | 0.4934 | 0.753 / 0.763 | 0.5121 / 0.5065 |
| `lev_bag` | 0.4806 | 0.4433 | 0.4524 | 0.4523 | 0.4434 | 0.4553 | 0.769 / 0.801 | 0.9801 / 0.7640 |
| `oza_boost` | 0.5942 | 0.5794 | 0.5751 | 0.5773 | 0.5790 | 0.5189 | 0.608 / 0.767 | 0.7749 / 0.6854 |
| `bole` | 0.5960 | 0.6009 | 0.6145 | 0.6018 | 0.5931 | 0.5540 | 0.570 / 0.759 | 0.7176 / 0.6526 |

- *The mixture is better for every member and worse for three of the four pools.* A member's own
  forecast scores better with the adaptive leaf in all four wrappers (last column). The pool of
  those members scores worse than the pool of `nb` members in `oza_bag` (+0.0066, se 0.0004),
  `lev_bag` (+0.0090, 0.0006) and `bole` (+0.0136, 0.0019), and worse than both pure pools in `bole`.
  That is no breach of the leaf's regret bound, which is per leaf, on the member's own rows.
- *Why.* An average of forecasts gains by the members' disagreement (the ambiguity term of Krogh and
  Vedelsby 1995), and a linear pool of calibrated forecasts is under-confident (Ranjan and Gneiting
  2010). The lean shrinks each member toward its shares, which is right for the member alone and
  removes part of what the average was going to remove anyway. Naive Bayes' over-confidence, a fault
  in one tree, is what the pool averages away. The same holds at 0% and 15% label noise (`nb` pool
  ahead of the `nba` pool by 0.0067 and 0.0068 in `oza_bag`), where the single tree prefers the
  mixture by 0.025 at 15%.
- *Boosting's pool is not a forecast in either library.* Its mean confidence is 0.57 to 0.61 at an
  accuracy of 0.76 to 0.78 (river's: 0.57 to 0.60), and its log loss (0.575 to 0.615; river 0.584,
  0.608) is worse than `oza_boost`'s first member read alone (0.5066) and the single tree (0.4923). Both
  libraries pool member probabilities linearly by `ln((1 - eps) / eps)`; each later member was fitted
  to a distribution tilted to the rows the earlier ones missed, and the pool is scored on the
  stream. A bound against river's boosting log loss holds rheon to a number that is itself worse
  than the base learner. With no label noise it is the same (confidence 0.58 to 0.63 at accuracy
  0.77 to 0.81), so it is the pool and not the flipped labels.
- *The hard switch that fdd964055 replaced* reads 0.5544 and 0.5693 here (the bisect's 0.5548 and
  0.5662): a member that is all shares or all naive Bayes is sharper, and a sharper member happens
  to offset an under-confident pool. Its members' own log loss is worse than the lean's in every
  wrapper but `bole`. That is two errors cancelling, and no reason to go back.

### The principled fix

**a. In an ensemble the lean is the pool's.** A member that has the two forecasts hands the wrapper
both, its shares `s_m` and its naive Bayes `b_m`. The wrapper pools each as it pools now (`s_bar`,
`b_bar`) and emits `s_bar + a (b_bar - s_bar)`, `a = clamp(A / B, 0, 1)`, `A` and `B` the leaf's
own sums taken on the pooled forecasts over stream rows at their own weight `w`, read before the
row. It is 608's rule moved to the object the stream scores, so 608's bound holds for the emitted
forecast against the better pure pool, and its `w_max` is the stream's largest row weight: the
Poisson count never enters, so the heavy-row question is answered by construction and needs no
learning rate. Two words of state a wrapper. Measured (column 6): it is the better pure pool to
0.0001 in both bags (+0.0001, se 0.0001 and 0.0002), and the same or better at 0% and 15% noise
and at `delta = 0.2`;
`bole` 0.5931, under both pure pools and under river by 0.0151 (0.0013); `oza_boost` 0.5790, which
is 0.0040 (0.0015) above the member lean and the one place it loses. The boosting figures are from
two separate chains (one of `mc` members, one of `nb`), since the scratch could not read both
forecasts from one member; the bags' are exact, the trees and draws being the same (*verify* the
boosting pair on one chain).

**b. A boosted pool is calibrated on the stream, or it is called a vote share.** One temperature on
the pooled log-odds (a power on the pooled probabilities, renormalised, for more classes), fitted
on stream rows before each is learned, keeps the argmax and brings `oza_boost` to 0.519 and `bole`
to 0.554, with the adaptive leaf then the best of the three leaves in both (0.5189 against `nb`
0.5290 and `mc` 0.5790; 0.5540 against 0.5583 and 0.5796). No fixed pool does it: the softmax of
the discrete vote is over-confident (0.78 to 0.88) and the logarithmic pools are no better
(`Q5_POOL=1..3`, *run*). My recalibrator is crude (a refit every 20 rows from row 0) and costs up to
0.003 where a pool was calibrated already, so take the size of the effect from it and not the
design. Even calibrated, boosting stays behind the single tree on this stream.

**c. Nothing changes in the tree.** Not the ensembles' default leaf: `nb` members are better in
bags today and worse in `oza_boost`, and (a) gets `nb`'s figure where `nb` is better and `mc`'s
where `mc` is, with a bound instead of a choice by outcome on one stream. Not a weight-aware step:
the lean is a leader on a quadratic loss and has no rate to scale, and the measured cost of heavy
rows is 0.0001 where the gap is largest. And not the bound's count.

**Until (a) is built**, a bag of trees pools better with `leaf_prediction = "nb"` (0.007 to 0.009
here); that is a line for the ensembles' docs, not a default.

### What the test should hold

1. **Parity with river, under river's rule, on the leaves where the two libraries do the same
   thing.** Pair by stream (`river_e1.py` draws the same rows) and take the tolerance from the paired
   standard error, which is a third to a tenth of the unpaired one. As measured: the single tree
   equal to five places on all three leaves; `oza_bag` `nb` +0.0007 (0.0006); `lev_bag` `nb`
   +0.0000 (0.0024) and `mc` +0.0002 (0.0022); `oza_boost` `nb` -0.0018 (0.0017); `bole` `mc`
   without its detector -0.0027 (0.0016). A two-sided band of 3 paired se: 1e-4, 0.002, 0.007,
   0.007, 0.005, 0.005. Best as a Python second-opinion test that runs river and computes the
   paired se itself (extended tier: river is pure Python); in Rust, river's means frozen with
   those bands. Not parity, and why: `nba` in the bags (river scores
   copies in-sample); `oza_boost` `mc` (-0.0162: river gives a member worse than chance a vote of 1,
   rheon 0); `bole` `nb` and `nba` (-0.0128, -0.0158: river's BOLE multiplies `lambda` by the rows
   seen over twice the member's correct weight, rheon by the member's own total, *read*; and the
   E1 test leaves `drift_delta` at its default, so its `bole` runs ADWIN and resets about 1.3 members
   a run, where river's has none and rheon's `bole()` preset turns it off).
2. **The pool's bound, the acceptance test of (a).** Per seed, the Brier score of the adaptive
   ensemble is at most that of the better of its own two pooled forecasts, plus 608's regret term
   with the stream's `w_max`, over the rows scored. An inequality, so no statistical tolerance, and
   it needs no river. For `oza_bag` the two pooled forecasts are also the same ensemble built with
   `nb` and with `mc` leaves (same draws, same trees), so the test can build them; where a member's
   own read steers the wrapper (a detector, boosting's `lambda`) it needs the wrapper to expose the
   pair. Today it fails: Brier 0.1614 against 0.1587
   (`oza_bag`), 0.1439 against 0.1399 (`lev_bag`), 0.2111 against 0.2025 (`bole`).
3. **The count's account, so the gap is not laid at the leaf again**: `lev_bag` at
   `delta = 0.01` within 3 paired se of river at `1e-4` (0.4190 against 0.4172, se 0.0032, so at
   most 0.427), with the reason in the comment.
4. **If (b) is built**: mean confidence within 3 se of accuracy, and the boosted pool's log loss no
   worse than its first member's own. Today 0.608 against 0.767 and 0.5751 against 0.5066.
5. **Meanwhile** the two loosened bounds stay as regression bounds and are named so; they are not
   "near river". The comment at `ensemble_oracle.rs` ~565 should lose its last sentence: the
   lean's regret under replication is 0.0001 of `lev_bag`'s gap.

A one-sided bound of the default against river makes sense only where the default should match or
win: `oza_bag` +0.0008 (0.0008), `oza_boost` -0.0084 (0.0016), the single tree -0.0210 (0.0022).

### What would change this

- A stream where one lean for the pool loses to the members' leans by more than its regret (deep
  trees, many features or classes; E1 is binary, 4 features, 2000 rows, and E2 was not run). Then
  pool three forecasts, the members' mixture beside `s_bar` and `b_bar`, by least squares on the
  simplex: a bound against the best of three, five words. `oza_boost`'s +0.0040 is the case to
  watch once the pair comes from one chain.
- Had the count swap not closed the leaves (27.9 against river's 28.1), something else in the
  pre-prune would be holding growth. It closed them.
- A stream where the boosted pool's fitted temperature sits near 1 would make (b) unnecessary
  there; at 0%, 5% and 15% noise here it is 2.1 to 3.5.

### Principle, cost, taste

- *Principle:* the lean is fitted on the forecast that is scored; a row is scored before it is
  learned, copies included; the bound counts rows the observers saw; a pooled boosting vote is not
  a probability until it is calibrated.
- *Cost:* (a) before the release or after. It is a method on the member trait, two words a
  wrapper, regenerated fixtures (schema 74 is unreleased). (b) is a new fitted parameter with no
  closed-form leader on the log-odds scale, so a design of its own; the cheap alternative is a
  sentence in the docs that boosting's probabilities are pooled vote shares.
- *Taste:* whether a bagged template should be offered a looser `delta` than a single tree's. I
  would say what `lambda` does (item 7 below) and leave `delta` the user's.

## Q6. glm: the dispersion at the start, and one far target

Asked by the worker who built Q1 and Q2 (branch `glm-gate-fable` at `1c1f110ab`, slot 7). Everything
marked *run* is from a scratch copy of that commit's `rheon-core` built outside the repo, with the
variants behind environment switches; the patch, the driver and every log are in `q6/` (its
`README.txt` names them). Slot 7 was not touched. The worker's figures reproduce (Gamma cv 2: 3.76 /
2.91 / 1.81 here against 4.15 / 3.15 / 1.89 in `calibration-2.log`, which predates the commit by two
hours).

**Answers.**

1. *The start.* Neither an upper bound on Pearson's estimate nor a count corrected for kurtosis. The
   statistic is the wrong one for the start under these families, and no bound built on it can be
   both safe and useful. The family's own likelihood is the principled source: the dispersion read
   from the **unit deviance**, which is the family's sufficient statistic for it, held to an **upper
   confidence bound** at the level's 95% (a chi-square bound on the Kish count is conservative for
   this estimate at every shape, see below). Pearson's estimate stays, as a **floor** under it, and
   only from rows whose own fit was precise. This revises Q2, where I chose Pearson and Student's
   `nu/(nu - 2)`; the calibration Q2 asked for is what showed both wrong.
2. *The far target.* Not a defect of the dispersion. One target at 1000 times its mean damages the
   **fit** (its squared error of `eta` goes from 0.009 to 1.15, *run*), and Pearson's estimate is
   the only part of the gate that sees it. The gate at `phi = 1` and the family's estimate alone
   both serve every one of those rows at a reading 18 to 130 times too low. Keep the reaction; that
   is the second reason for the floor.
3. *Shipping as built.* It is not less safe than `phi = 1` anywhere I could find that matters, and
   far safer where `phi > 1`. It is worse than `phi = 1` in availability at the start on the refit
   path (a third of the rows the true-`phi` gate serves are withheld over the first 120 rows at
   cv 2). On the path with no refit it is calibrated as built. So: safe to ship; but the fix changes
   the state's layout, so land it before the release if the release can wait for it (cost, below).

### What is wrong with Pearson's estimate here

Two separate things, in opposite directions (*run*, Gamma cv 2, estimate over the true `phi`, every
row of 1,000 streams, by the Kish count `nu`):

| `nu` | (2, 5] | (5, 10] | (10, 20] | (20, 50] | (50, 120] |
|---|---|---|---|---|---|
| Pearson as built: 10% / median / 90% | 0.05 / 0.52 / 34 | 0.11 / 1.81 / 47 | 0.29 / 3.10 / 51 | 0.67 / 3.54 / 39 | 0.89 / 2.75 / 19 |
| the family's estimate: 10% / median / 90% | 0.14 / 0.49 / 1.4 | 0.32 / 0.72 / 1.6 | 0.53 / 0.88 / 1.6 | 0.73 / 0.98 / 1.5 | 0.83 / 1.01 / 1.3 |

- **Low at the start.** A mean of squared residuals of a Gamma at shape 0.25 is a mean of a few
  draws from a law with excess kurtosis `6 phi = 24`: most draws are near 0 and read `r^2` near 1,
  so the median sits far under `phi` (at a known mean and `n` = 4 / 8 / 15 / 30 / 80 the median is
  0.23 / 0.37 / 0.55 / 0.72 / 0.86 of `phi`, *sim* `q6/estimators.py`). The gate then serves the
  streams where it came out low. `nu/(nu - 2)` corrects a mean under normal theory, not that.
- **High afterwards**, by 2 to 3.5 times in the median until the count is past 300 (median 2.19 at
  (120, 300], 1.49 at (300, 1000], 1.02 past 1,000). The recursive residual divides by `1 + h`,
  which is exact for a linear model and first order here. Under the log link `y/mu^ = (y/mu) e^-d`
  with `d` the fit's error, variance `v = phi s^2`, so
  `E r^2 = (1 + phi) e^(2v) - 2 e^(v/2) + 1 = phi (1 + (1 + 2 phi) s^2) + O(v^2)`:
  the fit's error enters `1 + 2 phi` times as strongly as the leverage says, and exponentially past
  that. On the refit path the first residuals are taken against a fit of a handful of rows, where
  `v` is past 1, and with no decay they stay in the sum. (The mean of the estimate over streams is
  1e11 to 1e12 times `phi` from a few such rows.) This is why the branch withholds 36,607 of the 105,516
  rows the gate at the true `phi` serves.

The family's estimate is as low in the median under a count of 10: it reads the same handful of
rows against a fit made from them. What differs is that its spread is narrow enough for a bound to
cover (90% point at 1.4 to 1.6 of `phi`, where Pearson's is at 34 to 51), and that it does not turn
high.

Why no bound on it works: an upper bound on an unbounded mean needs a tail assumption (Bahadur and
Savage). Take the family's: the bound's width at a candidate `phi` is `z sqrt((2 + 6 phi)/nu)`
relative, so it cannot certify any `phi` until `nu > z^2 (2 + 6 phi)`, about 70 rows at cv 2. Take
the estimate's own kurtosis instead and the bound inherits the under-estimate, which is what the
worker's `nu' = nu/(1 + 3 phi)` showed. The level's chi-square bound on Pearson (*run*
`pearson_ucb95`) still reads 2.32 / 2.30 / 1.46 at cv 2 and withholds 44,081 rows the true-`phi`
gate serves: worse on availability and not repaired.

### The principled fix

**The estimate.** Under the family the information about `phi` is in the shape of the bulk (how
small the small targets are, how many zeros), which the second moment discards. The unit deviance
carries it: for the Gamma `sum (ln(y/mu) - y/mu)` is the shape's sufficient statistic given the
mean. A row's information on `ln phi` (*sim* `q6/closed_form.py`):

| `phi` | 0.05 | 0.25 | 1 | 4 | 16 |
|---|---|---|---|---|---|
| likelihood, `a^2 psi'(a) - a`, `a = 1/phi` | 0.508 | 0.541 | 0.645 | 0.825 | 0.943 |
| Pearson, `1/(2 + 6 phi)` | 0.435 | 0.286 | 0.125 | 0.038 | 0.010 |

At cv 2 one row tells the likelihood what 22 tell Pearson. And the deviance residual is the right
recursive residual: `E d(y, mu^) = D0 + 2 (e^(v/2) - 1)`, so the fit's error enters once, as `1 + h`
assumes, not `1 + 2 phi` times.

- Keep one more decayed sum beside `S`: `S_D <- lam S_D + w d(y, mu^)/(1 + h)`, the same rows, the
  same weight sum. `fam.unit_deviance` exists; for the log link `ln y - eta` is one `libm::log`
  (the Gamma) and `mu^(2-p)` is the Fisher weight already in hand (the Tweedie).
- Gamma: `phi~ = 1/a`, `a` solving `ln a - psi(a) = D/2`, `D = S_D/W_S`. The closed form
  `a = (3 - h + sqrt((h - 3)^2 + 24 h))/(12 h)`, `h = D/2`, is within 1.4% of the root from
  `phi` = 0.01 to 50 (*sim*), so no special function is needed in the row's path.
- Tweedie: `phi~ = D`, the saddlepoint likelihood's estimate. At `p = 1.5` its median is 0.86 to
  1.19 of `phi` past a count of 10 (*run*; at a known mean its mean is 0.95 to 1.23, *sim*). Not checked near `p = 1` at small means, where the saddlepoint is
  poor (*verify*).

**The bound, not the mean.** The gate is a decision taken on an estimate, so the rows it serves are
selected for a low estimate; a posterior mean is the right number to print and the wrong one to
decide on. The level already decides on a 95% bound for this reason. For the fit's gate:
`phi_U = phi~ nu / chi2_(nu, 0.05)`. That bound is exact for a variance under normal theory, where a
row's information on `ln phi` is 1/2; the likelihood's is between 1/2 and 1 at every shape (table),
so it is conservative for the family's estimate asymptotically, whatever `phi` is. No kurtosis
enters and nothing is plugged in. Wilson and Hilferty's cube,
`nu/chi2 = (1 - c - z sqrt(c))^-3`, `c = 2/(9 nu)`, `z = 1.645`, gives the same calibration (*run*
`floor_wh95`) for one square root; the exact inverse each row cost more than 5 times the whole step. It also
retires the `nu <= 2` rule: the factor is 8.5 at 3, 4.4 at 5, 2.5 at 10, 1.84 at 20, 1.44 at 50 and
unbounded as `nu` falls, with no cut.

**Pearson as the floor.** The estimator's variance depends on the second moment alone
(quasi-likelihood), so where the family's shape is wrong the likelihood estimate converges to the
wrong number: a Gamma fit to log-normal amounts at cv 2 reads 0.34 of the true `phi` for good
(*run*). Pearson's is consistent there, and it is what sees a far target. So read
`max(phi_U, phi^_P)`, with `phi^_P` from sums of its own (`S_P`, `W_P`) that take a row's recursive
residual only where the fit at that row was precise, `phi_U s^2 <= 1/16` (the cut `precise` already
uses; at it the bias above is under 13% at every `phi`), and that each refit's commit reseeds as now.
The condition is known before the row's target is read, so it does not bias the residual.

Measured (*run*; realised squared error of `eta^` over the mean reading on the rows served, by
`nu`; 1,000 streams of 120 rows, the worker's generator and seed):

| Gamma cv 2 | (2, 5] | (5, 10] | (10, 20] | (20, 50] | (50, 120] | withheld of the 105,516 rows the true-`phi` gate serves | served of the 13,484 it withholds |
|---|---|---|---|---|---|---|---|
| `phi = 1` | 3.14 | 3.99 | 4.99 | 5.48 | 5.03 | 0 | 8,989 |
| as built | 3.76 | 2.91 | 1.81 | 0.83 | 0.50 | 36,607 | 2,369 |
| family estimate, `nu/(nu-2)` | 1.91 | 1.65 | 1.41 | 1.27 | 1.17 | 3,053 | 1,815 |
| family estimate at its bound | 1.56 | 1.21 | 0.89 | 0.88 | 0.90 | 9,123 | 330 |
| **and the Pearson floor** | 1.56 | 1.21 | 0.89 | 0.88 | 0.87 | 9,593 | 330 |
| max(family at its bound, Pearson as built) | 1.50 | 1.26 | 0.79 | 0.59 | 0.42 | 44,966 | 266 |

| the recommended form elsewhere | (2, 5] | (5, 10] | (10, 20] | (20, 50] | (50, 120] | withheld / true-`phi` served | served / true-`phi` withheld |
|---|---|---|---|---|---|---|---|
| Tweedie cv 2 (as built 4.84 / 3.15 / 1.43 / 0.73 / 0.47) | 1.37 | 1.04 | 0.85 | 0.80 | 0.75 | 9,077 / 103,836 | 271 / 15,164 |
| Gamma cv 1 (as built 1.38 / 0.93 / 0.74 / 0.65 / 0.65) | 0.68 | 0.51 | 0.60 | 0.68 | 0.71 | 5,022 / 114,556 | 150 / 4,444 |
| Gamma cv 0.5 (as built 0.78 / 0.76 / 0.76 / 0.84 / 0.78) | 0.35 | 0.45 | 0.52 | 0.67 | 0.70 | 4,158 / 117,294 | 29 / 1,706 |

Later, and under the wrong shape (200 streams; bins (2, 50], (50, 120], (120, 300], (300, 1000],
past 1,000):

| | `phi = 1` | as built | family at its bound, no floor | recommended |
|---|---|---|---|---|
| Gamma cv 2, 3,000 rows | 4.9 / 5.3 / 4.4 / 4.4 / 4.1 | 1.42 / 0.51 / 0.37 / 0.48 / 0.86 | 0.90 / 0.97 / 0.89 / 0.97 / 0.95 | 0.90 / 0.91 / 0.71 / 0.88 / 0.92 |
| log-normal cv 2 under a Gamma fit, 3,000 rows | 2.1 / 2.9 / 3.5 / 3.9 / 4.0 | 0.95 / 0.59 / 0.64 / 0.75 / 0.91 | 1.13 / 1.58 / 1.98 / 2.36 / 2.81 | 1.09 / 0.86 / 0.86 / 0.83 / 0.92 |
| Gamma cv 2, half-life 50 (three bins) | 4.6 / 4.4 / 4.1 | 1.24 / 0.49 / 0.75 | 0.88 / 0.80 / 0.82 | 0.88 / 0.75 / 0.69 |

What is left, and why: 1.56 on 161 rows of 3,000 at `nu <= 5` and 1.21 on 729 of 5,000 at
(5, 10]. The second is `s^2`'s own shortfall, not the dispersion's: at the true `phi` the same rows
read 1.23. The first is selection that no estimate from five rows removes; at cv 2 the bound's
factor of 4 to 8 there leaves 5% of those rows served.

### The far target

*Run*: Gamma, no decay, 200 streams of 4,000 rows, one target at 1000 times its mean at row 300
(the clean run of the same streams has a squared error of `eta` of 0.009 / 0.008 / 0.004 / 0.001 in
these windows):

| rows after it | realised squared error of `eta^` | `phi = 1` reads, serves | as built reads, withholds | family estimate alone reads, serves | recommended reads, withholds |
|---|---|---|---|---|---|
| 1 to 50 | 1.15 | 0.009, all | 67, all | 0.065, all | 70, all |
| 51 to 200 | 0.84 | 0.007, all | 42, all | 0.043, all | 48, all |
| 201 to 1,000 | 0.35 | 0.004, all | 11, 96% | 0.014, all | 14, 96% |
| 1,001 to 4,000 | 0.07 | 0.001, all | 1.4, 29% | 0.003, all | 1.5, 30% |

At row 2,000 the same: the fit's error rises from 0.0016 to 0.21, the branch reads 1.39 and
withholds 40%, the other two read 0.0015 and 0.003 and serve everything.

- The withholding the worker measured follows a real failure: the maximum-likelihood score
  `(y - mu)/mu` is unbounded in `y`, and one such row moves `eta^` by a root mean square of 1.07 at
  row 300 and 0.46 at row 2,000. For the first 50 rows at row 300 the true error is past the gate's
  limit; withholding is the right decision there, and `phi = 1` gets it wrong on every row.
- The reading is 6 to 60 times the realised error, so the gate stays shut longer than the limit
  asks. That is the honest price: the damage is one row's bias, and a variance summary can say
  "something is wrong" but not how much. It errs toward withholding, it passes under decay, and with
  no decay it thins as `1/n` like the damage does.
- The cure, if one is wanted, belongs to the fit (a bounded score, or `max_step`, which this
  configuration leaves infinite as the worker's does), not to the dispersion. A dispersion made
  robust to that row would make the gate serve a broken fit. The deviance is linear where Pearson
  is quadratic (the family estimate moves 0.065 against 67), which is why it cannot be the only
  estimate.

### Shipping the branch as built

Against `phi = 1` (the branch's own `s^2`, *run*):

- *Rows served that the gate at the true `phi` withholds* (first 120 rows, 1,000 streams): cv 2,
  2,369 against 8,989 (Tweedie 1,945 against 10,112). cv 1, where `phi = 1` is the truth: 422 of
  4,444 against 0, their realised error 0.92, inside the limit (Tweedie 307, at 1.14). cv 0.5: 32
  against 0.
- *Rows it withholds that the true-`phi` gate serves*: cv 2, 36,607 of 105,516 (35%) against 0; cv 1,
  7,635 (7%) against 0; cv 0.5, 5,511 against 2,764: it serves fewer rows than `phi = 1` even where
  `phi` is 0.25. Over 3,000 rows at cv 2 it is 10,709 of 597,110 (1.8%), nearly all before row 300.
- *Past the start*: `phi = 1` under-reads by `phi` on every row for good (4 to 5 times at cv 2, and
  under a half-life). Past a count of 50 the branch's reading is never under the realised error:
  realised over read is 0.37 to 0.86, so it over-reads, and withholds, until the count is past 1,000.
- *No refit* (`adaptive_refit` off, the level's start): as built, realised over read is 0.85 to
  1.21 at every count and every family, where `phi = 1` reads 4.0 to 4.7 at cv 2. The level waits before the
  recursion starts, so neither defect above arises. Nothing to fix on that path.
- *A far target*: as built is the only one of the three that withholds a damaged fit.

So nowhere is it less safe than `phi = 1` by more than a few hundred rows inside the limit, and at
`phi > 1` it is safer in every cell. What it costs is availability at the start of a refit-path
stream with a heavy dispersion, and its docs must not claim calibration under a count of 20 there
(its test prints those bins and does not hold them, which is honest).

*Cost, not principle.* The fix widens the dispersion's state from `[S, W_S]` to
`[S_D, W, S_P, W_P]`, 16 to 32 bytes a target. Schema 74 is unreleased, so before the release that
is a regenerated fixture; after it, it is a loader under rule 5. If the fix cannot land first,
widening the field now and filling it later avoids the loader. Speed, scratch build, not tuned
(*run* `q6/bench.log`, half-life 200, load 4): the deviance sum is +3% (Gamma) and +7% (Tweedie) on
the branch's step, the whole form +7% and +11%, on top of the +8% and +13% the worker measured for
the branch. The scratch recomputes the Tweedie's powers and reads the estimate twice a row, so a
careful build should be under that; it needs the worker's ABBA on both platforms before it is
taken.

### The test that should hold

1. *The start* (the worker's `calibration_at_the_start_by_count_and_by_reading`, its five streams,
   held now instead of printed): in every bin past a count of 5, realised over read at most 1.3
   (measured at most 1.21); at (2, 5], at most 1.75 (measured 1.56 for the Gamma at cv 2 and 1.37
   for the Tweedie). Against the gate at the true `phi` on the same rows: at most 5% of the rows it
   withholds are served (measured 1.7% to 3.4%), and at least 88% of the rows it serves are served
   (measured 91% to 96%). The first bound fails as built (3.76) and for the family estimate under
   `nu/(nu - 2)` (1.91); the last fails as built (65%).
2. *The floor is not paid for under the family*: Gamma cv 2, 3,000 rows, the bin (120, 300]:
   realised over read at least 0.6 (measured 0.71; 0.37 as built, 0.33 for a max with the
   unrestricted Pearson sum).
3. *The wrong shape*: log-normal amounts at cv 2 under a Gamma fit, counts past 300: realised over
   read at most 1.1 (measured 0.83 to 0.92). The family estimate alone fails it (2.4 to 2.8).
4. *A far target*: after one target at 1000 times its mean at row 300, the next 50 rows are
   withheld, and the clean run of the same stream withholds none. `phi = 1` and the family estimate
   alone fail it.
5. *The oracle*: at 6,000 rows with no decay, the Gamma's estimate against the root of
   `ln a - psi(a) = D/(2 n)` with `D` statsmodels' `deviance` on the same rows and the root by
   `scipy.optimize.brentq` over `scipy.special.digamma`, within 3% (the closed form's 1.4% and the
   recursion's); the Tweedie's against statsmodels' `scale="dev"`. The floor against `scale="X2"`,
   as the worker's oracle does now.
6. *Both sides of the precise cut*: a row at `phi_U s^2` just under 1/16 joins Pearson's sums and
   one just over does not.

### What would change this

- A stream family where the deviance estimate at its bound serves rows that realise more than 1.3
  times their reading past a count of 10 under the true family. I found none in Gamma cv 0.5 to 2
  and Tweedie `p = 1.5` at cv 1 and 2; the Tweedie near `p = 1` and the inverse and power links are
  not run (the `1 + 2 phi` algebra above is the log link's).
- Targets recorded on a coarse grid: `-ln y` reads the grid at the small end (McCullagh and
  Nelder's reason for preferring Pearson for the Gamma). The effect is logarithmic and bounded by
  the float range, and the floor does not protect against it since it errs high or low with the
  rounding. Worth one case with targets rounded to two digits (*verify*).
- If the level's seed is to carry the family estimate too: the level keeps no `sum w ln y`. Starting
  `S_D` at the value whose estimate equals the level's own Pearson `phi^` (one digamma at
  identification) needs no new level state; that path is calibrated as built, so I did not run it
  (*verify*).
- If availability under a short half-life matters more than the bound: at a half-life of 50 the
  count stays near 145 and the 95% factor near 1.22 for good (realised over read 0.69 to 0.88).

### Principle, cost, taste

- *Principle:* decide on a bound, not a mean; take the estimate from the family's sufficient
  statistic; keep the second-moment estimate where it is the consistent one and take its residuals
  only where their normalisation holds; a far target's withholding is the gate working.
- *Cost:* the layout and the per-row work above, and whether it lands before the release.
- *Taste:* the bound's confidence. 95% is the level's. At 90% the start reads 1.55 / 1.25 / 1.02 at
  cv 2 and serves 2,086 more rows of 120,000; at 80% it is past 1 at every count (1.84 down to 1.04,
  run without the floor).

## Q7. glm: the first bin after Q6 was built

Asked on the worker's build of Q6 (`02d8b20d9`, slot 7). *Run* here is a scratch copy of that
commit outside the repo, 4,000 streams of 120 rows on the worker's generator; logs, driver and patch
in `q7/`. Slot 7 was not touched.

**Answers.**

1. *Whose shortfall.* The bound's, and not the cube's. It is not `s^2`'s: at the true `phi` the
   rows served at a count of 2 to 5 read 0.91 (the worker's log), so `s^2` covers them. My Q6 note of
   1.23 was the (5, 10] bin, which is `s^2`'s and still is.
2. *What fixes it.* None of the three offered. Weigh a row in the family's sums by the noise's share
   of its predictive variance, `k = 1/(1 + h)`: `S_D <- lam S_D + w k d~`, `W <- lam W + w k`. No new
   state, one multiply. For the Tweedie also: the sums start at the first positive target.
3. *Shipping `02d8b20d9` as built.* Safe, and better than both earlier forms in every cell. Its
   bound does not hold its stated confidence under a count of about 20, which the docs must not
   claim. The fix has no layout, so it needs no loader whenever it lands; it changes which rows are
   served at a start, so before the release is the better time.

**What the bin is.** At cv 2, 85% of the rows at a count of 2 to 5 should be withheld (10,142 of
12,000 by the gate at the true `phi`). The rows served there are mostly the bound's misses. That
is why the ratio does not move with the confidence (2.01 at 0.95, 2.03 at 0.90): the confidence
sets how many misses there are (663 rows, then 1,281), not how wrong one is. So the bin's ratio
measures the bound's coverage through selection, and the direct measure is cleaner (*run*, share of
all rows whose bound alone is under the true `phi`):

| count | (0, 2] | (2, 5] | (5, 10] | (10, 20] | (20, 50] | (50, 120] |
|---|---|---|---|---|---|---|
| Gamma cv 2, as built, 95% (claims 5%) | 6.4% | 12.2% | 9.7% | 6.2% | 3.8% | 2.3% |
| as built, 90% (claims 10%) | 21.6% | 23.5% | 18.7% | 13.4% | 8.9% | 5.9% |
| as built, slopes drawn from the prior | 5.7% | 10.8% | 7.3% | 4.5% | 2.7% | 1.7% |
| as built, half-life 20 | 0.8% | 13.6% | 10.6% | 6.0% | 2.3% | 1.4% |
| **noise-share weights**, 95% | 0.0% | 0.9% | 1.4% | 1.4% | 1.3% | 1.3% |
| noise-share weights, 90% | 0.5% | 3.7% | 4.5% | 4.4% | 4.0% | 3.7% |

The bound misses at twice its rate under a count of 10. The cube is not why (it errs high there,
as the worker says), and neither is a prior wider than the truth (third row). The exact quantile
would serve more of these rows, not fewer.

**Why, and the fix.** `1 + h` is the exact normalisation of a recursive residual in a linear
Gaussian model whose prior is true. Here it is first order, and worst where `h` is large: the first
rows, whose predictive variance is mostly the fit's own error. Q6 found this for Pearson's residual
(it runs high) and kept only the precise rows; the deviance residual's fault is in its lower tail,
and those rows still enter `S_D` and `W` as whole rows. A row says about the noise what the noise's
share of its predictive variance lets it: `1/(1 + h)`. Weighting by it is the smooth form of
Pearson's precise-rows rule and of the level's wait, it needs no `phi` (`h = W(eta) s^2`), and the
count becomes rows of noise information, so the bound widens exactly where the estimate is thin. I
have not derived the lower tail at large `h`; the evidence is the table, in three designs.

It is a condition on the row, not a count: no cut on `nu` (the rule against row thresholds), and no
second bound.

*Run*, Gamma cv 2, as built against the weights (the bins are by each form's own count):

| | first bin (2, 5]: realised / read (rows) | the other bins | served of the rows the true-`phi` gate withholds | served of the rows it serves |
|---|---|---|---|---|
| as built, 95% | 2.01 (663) | 1.20 / 0.94 / 0.87 / 0.85 | 1,009 of 45,400 | 90.5% |
| weights, 95% | 1.03 (323) | 0.85 / 0.75 / 0.81 / 0.83 | 85 | 88.4% |
| weights, 90% | 1.20 (910) | 0.97 / 0.86 / 0.89 / 0.87 | 324 | 90.5% |
| as built, slopes from the prior | 2.43 (590) | 1.31 / 1.08 / 1.02 / 0.85 | 840 | 88.4% |
| weights, slopes from the prior | 1.25 (212) | 0.89 / 0.88 / 0.95 / 0.81 | 59 | 86.7% |
| as built, half-life 20 | 2.44 (604) | 1.31 / 0.95 / 0.78 / 0.73 | 1,055 | 88.4% |
| weights, half-life 20 | 1.15 (316) | 0.90 / 0.76 / 0.74 / 0.72 | 124 | 86.3% |

The cost is two points of the servable rows over the first 120. At 0.90 the weighted form serves
what the built form serves at 0.95 with a third of its misses. Gamma cv 1: 93.8% against 95.7%,
misses 21 against 393. Tweedie `p = 1.5`, `phi = 4`: 88.5% against 91.2%, 73 against 805.

**The Tweedie at `p = 1.1`, `phi = 4`** has a second cause. 70% of its targets are 0, and before
the first positive target the dispersion is not identified: zeros alone fix `mu^(2-p)/phi`, not
`phi`, and as the fit follows them down their deviance `2 mu^(2-p)/(2-p)` goes to 0 with it. As
built, 511 rows are served before any positive target, and the rows it should withhold realise 3 to
4 times the limit when served. Let the sums start at the first positive target (while they are
empty a zero target does not start them: no state). With the weights as well (*run* `Q7=9`):

| count | (2, 5] | (5, 10] | (10, 20] | (20, 50] | (50, 120] | misses | servable rows served |
|---|---|---|---|---|---|---|---|
| as built | 2.25 | 1.82 | 1.03 | 0.85 | 0.78 | 1,879 of 60,130 | 93.6% |
| weights and the positive start | 0.72 | 0.77 | 0.74 | 0.77 | 0.72 | 334 of 52,193 | 90.2% |

Its bound alone still runs under `phi` on 7.5% of rows past a count of 50: the mean deviance reads
a sparse, nearly Poisson Tweedie low, as the Poisson's deviance does at small means. The Pearson
floor carries it there (realised over read 0.72). A commit whose buffer holds no positive target
should not seed the sums either (*verify*; not in the scratch).

### Shipping `02d8b20d9` as built

- First bin at cv 2: 2.01, where `phi = 1` read 3.14 and the Pearson build 3.76; and it is 663 rows
  of 480,000, realising 1.25 against a limit of 1.
- Rows served that the gate at the true `phi` withholds (Q6's 1,000 streams): 264 of 13,484,
  against 2,369 for the Pearson build and 8,989 for `phi = 1`.
- Every bin past a count of 10 reads at or under 1 in the five streams.
- Known and to be said: under a count of about 20 the bound misses at up to twice its stated rate;
  a Tweedie start of zeros is served before its dispersion is identified (`p = 1.1`, `phi = 4`:
  1.8 to 2.3 under a count of 10).

So nothing in it is worse than what it replaces. Both fixes are a few lines at the residual's site
with no state; the weights move the fixtures' sums (regenerate, no layout change).

### The test bound

With the weights (4,000 streams, the five streams, at 0.95 and at 0.90):

1. *Coverage, directly* (the test this bin was standing in for): in every count bin of at least
   2,000 rows, the share of rows whose bound alone is under the true `phi` is at most `1 - c`
   (measured at most 1.4% at 0.95 and 4.5% at 0.90 at cv 2; 2.6% at cv 1; 3.6% at cv 0.5). As built
   it fails (12.2%).
2. *Misses*: of the rows the gate at the true `phi` withholds, at most `1 - c` are served, in
   every bin holding 500 of them (measured at most 0.5% at 0.95, 1.1% at 0.90).
3. *The first bin*, (2, 5]: realised over read at most 1.5 (measured 1.03; 1.20 at 0.90; 1.25 with
   slopes from the prior; 1.15 under a half-life of 20; 200 to 900 rows each, so the margin is for
   sampling). Every later bin at most 1.3 as in Q6 (measured at most 0.97).
4. *Availability*: at least 85% of the rows the true-`phi` gate serves (measured 88.4% at cv 2).
   This replaces Q6's 88%, which was read from 1,000 streams of the unweighted form.
5. *Tweedie*: no row is served before a positive target; at `p = 1.1`, `phi = 4`, every bin past a
   count of 2 at most 1.0 (measured at most 0.77).

If it ships as built instead, the honest bound for (2, 5] is a regression bound, named as one: at
most 2.5 at cv 2 (measured 2.01 to 2.03; it is 2.43 with slopes from the prior and 2.44 under a
half-life of 20, so not a bound for those), and tests 1 and 5 cannot be held.

### Not asked, in the same log

`not-run-cases.log`, Gamma cv 2 with targets rounded to 1 at a mean near 16: realised over read
climbs to 28 with the count. A ratio that grows with the count is a bias, not a variance. A third
of those targets round to 0 (`P(y < 0.5)` is 0.33 at shape 0.25 and mean 16), which the Gamma does
not take, so the fit learns the upper two thirds and its mean sits about `ln 1.5` high. No
dispersion reads that; it is the fit's, and a matter for the docs on rounded targets (*verify*).

### Principle, cost, taste

- *Principle:* a residual counts toward the noise by the noise's share of its variance; a
  dispersion is read only once the rows identify it.
- *Cost:* two points of availability over a start; regenerated fixtures.
- *Taste:* the confidence, as in Q6. With the weights the bound is conservative at every count
  (1.3% where it claims 5%), so 0.90 is a defensible default; I would keep the level's 0.95.

---

## Not asked, found on the way

1. **`rho q` under decay** (Q1, defect b): a correctness defect in unreleased code, and the one item
   here I would fix before the release whatever else is decided.
2. **Zero-spread units** (Q1, defect a): small, and it breaks a promise the docstring makes.
3. **`"quantile"` emits a zero-width interval from one residual** (Q3): a categorical failure by the
   library's own yardstick, in unreleased code.
4. **Leaf intervals under a label delay** (Q3): calibrated at learn time. Refuse them under
   `embargo` / `label_clock`, or say so, until the bank-level form exists (*verify*).
5. **`glm`'s noise gate is off by default** (Q2): the model's gate alone leaves low-noise targets
   open. A default, so the user's.
6. **The comment at `ensemble_oracle.rs` ~565 names the wrong mechanism** (Q5): the lean's regret
   under replication is 0.0001 of `lev_bag`'s gap; the bound's count is 0.030 of it.
7. **What leveraging's `lambda` is** (Q5): `k` copies count as `k` rows of evidence, so at
   `lambda = 6` a `delta` of `1e-4` acts as `delta^(1/6) = 0.22`, a grace period of 50 is 8 stream
   rows and the tie threshold is reached after 307 rows where a single tree needs 1842. Counted as
   one row at weight `k w`, `lev_bag` is the single tree (0.4914, 2.0 leaves, *run*
   `Q5_IMPORTANCE`): on E1 that inflation is the whole of leveraging's lead. It is the method as
   published and as river runs it, so not a defect, and the docs should say it in those terms.
8. **The ensemble's byte cap is shared**: 256 KiB over ten members is about 25 KiB a tree, and at
   `delta = 0.2` `lev_bag`'s members hold 75 leaves with 60 active (*run*). A user who grows bagged
   trees meets the cap early; worth a line where `max_state_bytes` is documented.
9. **A new leaf's lean starts at 0** (Q5): letting the children take the parent's lean sums in
   proportion to their weight reads 0.002 to 0.004 better in all five configurations (paired 2.4 to
   14.5 se, *run* `Q5_INHERIT`). A question of the prior, small, and on one stream; a trial for the
   single tree, where (a) does not reach.
10. **A majority leaf emits exact zeros**: `lev_bag`'s `mc` members score 0.67 on their own and its
    `nb` members 0.98, above `ln 2`, and only the pool rescues them. The lean is Brier's leader, and
    Brier does not see a zero as log loss does.
11. **The level's bound is on Pearson's statistic too** (Q6): on the path with no refit,
    realised over read is 0.85 to 1.21 at every count (*run* `q6/level_pearson.log`), so nothing
    shows there. At cv 2 the level withholds about 117 rows a stream before the fit is served,
    which is past the count where the skew matters.
