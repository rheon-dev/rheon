# PLAN 1133 rework: which rule (answer to the builder's question at cad6addbc)

Fable, 2026-12-25. Checked with numpy alone (`q_check.py`, output `out/q_check.txt`):
a regression with AR(1) errors of known `phi`, the information `sum f f'` of
`f_t = x_t - phi x_{t-1}`. The builder's library build was not rerun.

## Answer

**Build Q.** R2 as I wrote it is wrong and the builder's counterexample is right. Y is
the correct form of what R2 meant, and Q is Y with its one real defect cured. No
smaller change is honest for 2.3.0.

## 1. The derivation and the counterexample

- **R1 holds.** `g^2 m'Cm <= 1/n`: over 4,000 random designs the largest
  `g sd(L) sqrt(n)` was 1.002.
- **R2 fails, for the reason the builder gives.** Conditioning on `L = m'beta` removes
  the whole error along one direction whatever the size of `m`. `x1 = +1, -1` by
  turns, `x2 = x1 + 1e-4 eps`, 144 rows, AR 0.8: a move of either feature by its own
  size costs 713 innovations and R2 reads 0.0465 and 0.000008: the builder's figures
  to the digit (`out/q_check_144.txt`). On 145 rows, where the mean is 1/145, the
  cost is 612 and R2 reads 22.6. A reading that swings 500-fold on a mean of 0.007
  is no reading. R2 also
  reads 0 for any lone feature, at any mean but exactly 0: `v` alone is unheld. Both
  are my error, not a slip in the prototype.
- **Y is what R2 meant**: the level's error is taken off once, as a deviation, not
  projected out. On the same case Y and Q read the full 713 (612).

## 2. Is Q right

Yes, and it carries a guarantee that can be tested. With `u_i = rms_i beta_i / sigma`,
`lambda = sd(m'beta) / sigma` and `l_i` as below, a start that passes Q has, for every
feature,

    rms_i sd(beta_i) / sigma  <=  lambda + 2 sqrt(l_i + max_se^2)

That is the error on a row where the feature alone moves by its own size. It follows
in three lines: `Q_i <= max_se` gives `Y_i^2 <= l_i + max_se^2`; `Y_i^2` bounds both
`v_i - a_i^2` and, where `a_i > lambda`, `(a_i - lambda)^2`; so
`v_i <= Y_i^2 + (lambda + Y_i)^2`. Of 60,000
adversarial designs (near copies, near constants, slow features, shifts, alternating
signs, indicators; one to three features, 60 to 600 rows, five values of `phi`)
48,114 pass Q and none breaks the bound. The largest such error among them is 2.0
innovations: a column of ones at AR 0.95 and 100 rows, which is the level's own
error. The gate before passes 421 (two features `1 + 1e-4 eps`); V passes 713.

What Q does not hold, by the coordinator's decision, is what the errors' own filter
hides: the level's raw error `lambda`, at most `1 / (g sqrt n)`, and a slow feature's
`l_i`. Both are a few innovations at most, on the one row of such a move.

Each of its three parts has a case that needs it:

| part | without it |
|---|---|
| the feature's root mean square, not its deviation | two features that barely move open, and are hundreds of innovations off when one moves |
| one level's worth taken off (`Y`) | indicators, and ones beside a feature, wait as under ccc106652 (the level known to 0.1 innovations) |
| the feature's own part read at most at `1/n` | a slow feature of mean 0 and every lone carrier wait `1/(1 - phi)^2` times longer; under a `half_life` they turn (Y: 48% of rows served at 60) |

**The `1/n` term is an honest uncertainty, not a row count.** `l_i` is the variance of
`u_i` were the feature alone. Read in the feature's size as the prediction's filter
passes it, `sqrt(H_ii)`, that same variance is exactly `1/n`: it is the standard
error of the coefficient's part of a one-step prediction at the rows in hand. It
moves with the weights, the decay and `max_se`; nothing is tuned. The gate already
holds the same standard for a polynomial: `se(phi) = sqrt((1 - phi^2) / n)` is
`1/sqrt(n)` at `phi = 0`. A row count in the forbidden sense is a number chosen on
test data that does not follow from a stated uncertainty. This one is `1/max_se^2`.

**The cap on R1 is sound.** `g lambda <= 1/sqrt(n)` is an identity of the fit. Under a
decay `g` is read at today's parameters and `R` holds older gradients, so the reading
strays past its own bound by about the scatter of `1 - phi` (`se(phi) / (1 - phi)`,
23% at a half-life of 60 and AR 0.8; derived, and the builder's guess at the cause,
not traced in a run). Holding a reading to a bound it cannot exceed is not a tuned
number. The level's reading still binds where `g > 1` (ones at AR -0.8: 0.083
against the feature's 0.046).

**Units, order, basis.** Free of the target's and each feature's scale, and of the
features' order (every term is one feature's own, or `m'beta`). Not free of a change
of basis, nor of a shift of a feature beside a constant: ones beside `5 + v` opens at
1,065 and beside `29 + v` never. That is the reading itself (a move by 29 deviations
does cost 2 innovations), it is no worse than 2.2.0 (5,394 and never), and it is PLAN
1142's to cure.

**Simpler rules, considered.** The prediction's standard error over the moves the
rows have shown is `sqrt(k/n)` for every design, so it holds no split. Y alone keeps
the level's standard for slow features. Q without Y (the plain excess over `l_i`)
keeps it for indicators. The gate before plus a split check is not smaller: the split
check is Q's first term with Y in it, and the gate before's own part keeps the cliff
at a constant, the turning and a column of ones at 2,775 rows.

## 3. What it costs users

From the builder's table, against the gate before: starts that opened under 100 rows
on a feature with a mean open one try later (72 to 108); `v` does not move; ones
2,775 to 108, ones at AR 0.95 never to 162, two indicators 710 to 140, ones beside
`v` 2,397 to 140. First 100 rows served within 0.6% to 4.5% of the innovations'
variance at the median (worst seed 13%, seven indicators).

Under a decay Kish's count is about 2.9 half-lives. A feature with a mean is not
served while that is under `1/max_se^2`: a half-life under 35 rows at the default.
That is right and must be said, not cured: at a half-life of 30 the fit rests on 87
rows' worth and each coefficient's part of a prediction is known to 0.107. The
remedy is the user's: `max_se` of `1/sqrt(2.9 half_life)` or more. The same floor
already holds for an autoregressive coefficient near 0 (derived, not run).

## 4. A smaller change for 2.3.0?

No. The base ships the 400-to-700-innovation hole and a column of ones that never
opens; ccc106652 ships the late and never starts; Q is one function and a cap, adds
no state, and is the only one of the three with a stated bound. The per-row gate
(PLAN 1142) stays its own task.

## The rule to build, exact

In `fit` and `Run::gate`, for the regressors not always 0, with `n` Kish's count, `H`
the mean outer product of the gradients (`R` in a run), `C = H^-1 / n` its regressors'
block (the covariance of `beta` over `sigma2`), `r_i` and `m_i` the root mean square
and mean of the differenced regressor:

    lambda^2 = m' C m
    v_i      = r_i^2 C_ii
    a_i      = r_i |(C m)_i| / lambda          (0 where lambda = 0)
    Y_i^2    = max(0, v_i - a_i^2) + max(0, a_i - lambda)^2
    l_i      = r_i^2 / (n H_ii)
    Q_i^2    = max(0, Y_i^2 - l_i) + min(l_i, 1/n)             Q_i <= max_se
    level:     min(g lambda, 1/sqrt(n)) <= max_se,   g = |A(1) / C(1)|

A polynomial's coefficient is read as before. No regressor is "the constant" (R3):
`size`, `level_carrier` and the unit's use of `is_constant` go. A reading that is not
finite withholds.

## Its reason, for docs/records/ARIMA-DESIGN.md

- **A regressor's coefficient is held for what the other regressors take from it,
  and the level for what a prediction reads of it** (PLAN 1133). A feature that
  moves by its own size, alone, mispredicts by `r_i sd(beta_i)`: its coefficient is
  read in its root mean square, since a feature that has barely moved shows no other
  size. Two such features with no constant opened at row 62 to 93 under the
  deviation's reading and were 70 to 630 innovations off when one moved. From that
  error two parts are not held at their raw size, because a one-step prediction does
  not read them. One level's worth, `lambda`: the level's own error, of which the
  prediction reads `g = |A(1)/C(1)|`; held as `g lambda`, which the fit bounds by
  `1/sqrt(n)`. And the feature's own part `l_i`, what its rows would leave were it
  alone: read at most as the prediction reads it, which is `1/n` exactly. What is
  left, the part the other regressors add, is held in full. A start that passes has
  `r_i sd(beta_i) <= lambda + 2 sqrt(l_i + max_se^2)` for every feature. Holding the
  level itself to `max_se` (2.2.0 for a column of ones) cost `1/(1 - phi)^2` times
  the rows of any other coefficient and never opened from an autoregression of 0.9
  up. Projecting the level out (variance given `m'beta`) reads 0 for any lone
  feature and swings with a mean near 0. The reading is not free of a shift of a
  feature beside a constant; a row's own leverage is (PLAN 1142).

## Tests it needs

1. Each `max` and `min` on both sides, in both gates, at the bound times `1 +- 1e-6`:
   `Y^2 - l` above and under 0 with `l` above and under `1/n` (four cases: ones beside
   `5 + v`; a near copy; `v` alone; ones alone), `a` above and under `lambda`,
   `lambda = 0` (means exactly 0), the level binding (`n < 1/max_se^2`, ones at AR
   -0.8) and capped (a run whose `R` holds another `g`).
2. **The guarantee, as a property test in Rust** with `crate::oracle`: random designs
   of the kinds in `q_check.py`; where the gate passes, `r_i sd(beta_i) <= lambda + 2
   sqrt(l_i + max_se^2)`.
3. Withheld through the stream, start and running gate: the alternating copy at
   `1e-4` and `0.01`, `v` and its copy `+ 0.1`, a sine and its copy, two `1 + 1e-4
   eps`, one beside ones. With the gate before's figure in the test's words.
4. Each part needed: indicators open near `1/max_se^2`; a slow feature of mean 0 is
   served under half-lives of 60 and 300; `v` opens where it did.
5. Scale (powers of two exactly, another factor to a tolerance), the features' order
   permuted, an exact and a jittered constant on one row, a trend's step at any
   values, no turn past the first rows at half-lives of 60 to 3,000.
6. The floor: a feature with a mean at a half-life of 30 is not served at 0.1 and is
   at 0.12.
7. SARIMAX: `Q_i` and the level from its covariance and its inverse's diagonal; the
   start opens at the first try they pass.
8. Rounding: `v_i - a_i^2` is a difference of large numbers at high persistence.
   Indicators and ones beside `v` at AR 0.98 open where exact rationals say.

## Not checked

The library build of Q (the builder's figures are taken as given). Moving-average
and seasonal terms, `d`, `D`, weights, by my own hand. `l_i` and `a_i` under a decay,
where `R` holds older gradients. The rounding in test 8. SARIMAX. The half-life
floor for a polynomial near 0. Whether the guarantee's constant can be tightened.
