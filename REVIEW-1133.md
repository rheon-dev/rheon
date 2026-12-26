# PLAN 1133 as built (refs/vm/survivors-x at ccc106652): review

Fable, 2026-12-25. Built and run in slot 3 (macOS arm64). "The gate before" below is
main at 750ed1d77 (the wheel in `.claude/coord/wheels/`): 2.2.0's start gate, before
1108 and 1133, with 2.3.0's step. It is not the released 2.2.0 wheel.

## Verdict

**Not as built. Hold the `sarima` change, rework it (rules R1 to R6), take 1135 now.**

The code does what its message says and does it correctly: SARIMAX agrees (9 of 9
here, 6 of 9 fail on the gate before), the rule is continuous and free of scale, the
level check is needed for indicators, the fixtures pass on this Mac (94 of 94), and
the unit tests stand on both sides of each condition (60 pass).

What is wrong is the standard it extends. 2.2.0 holds a column of ones to "the level
known to 0.1 innovations". The design record gives that no reason (the regressors'
check exists for an unidentified split; the constant got its root mean square "so a
constant's coefficient is checked too"). A one-step prediction reads only
`|A(1)/C(1)|` of the level (0.2 at an AR(1) of 0.8, 0.05 at 0.95), so the standard
costs `1/(1 - phi)^2` times the rows any other coefficient's does. 1133 carries it
from a column of ones to every feature with a mean. Measured, that withholds
thousands of rows of predictions that are within about 1% of the best possible,
never opens from an autoregression of about 0.9 up, and under a short `half_life`
serves nothing or turns on and off.

1133 also does one thing that matters and must be kept: it withholds a start whose
level is split between features that barely move. The gate before opens there and
is 70 to 630 innovations off on the row one of them moves.

A prototype that keeps the second and drops the first is measured below
(`prototype-V.diff`, never committed; slot 3 is restored and rebuilt at ccc106652).

**If 2.3.0 cannot wait for the rework**, merging as built is the safer of the two
fallbacks (the base keeps the 70-to-630-innovation hole), after F1 to F4.

## What was measured

AR(1) target about the features' part, 16 seeds a case (6 at 0.95), default `max_se`.
`MSE` is squared prediction error over the innovations' on the same rows: 1.000 is
the best any predictor can do.

### Opening row (median) and what the wait buys

| features | gate before | as built | prototype V |
|---|---|---|---|
| `1 + 0.5 v`, AR 0.8 | 72 | 365 | 72 |
| `1 + 0.1 v`, AR 0.8 | 72 | 1,850 | 72 |
| `1 + 0.5 v`, AR 0.5 | 108 | 243 | 108 |
| `1 + 0.5 a`, `a` an AR(1) of 0.9, AR 0.8 | 243 | 1,850 | 72 |
| two indicators that sum to 1, AR 0.8 | 710 | 3,596 | 93 |
| `1 + 0.05 v`, AR 0.95 | 202 | never (20,000 rows) | 202 |
| a column of ones, AR 0.8 | 2,775 | 2,775 | 72 to 108 |
| a column of ones, AR 0.95 | never (30,000) | never (30,000; also at 4 MiB) | 162 |
| ones beside `v` (mean 0), AR 0.8 | 3,596 | 3,596 | 93 |

On the rows the gate before served and the build withholds:

| case | rows | gate before, MSE median (worst seed) | last value | `(0,1,1)`, no feature | as built at `max_se=0.3` |
|---|---|---|---|---|---|
| `1 + 0.5 v`, 0.8 | 4,712 | 1.011 (1.029) | 1.24 | 1.21 | 1.011 (1.23) |
| `1 + 0.1 v`, 0.8 | 32,268 | 1.003 (1.005) | 1.12 | 1.11 | 1.003 (1.02) |
| `1 + 0.5 v`, 0.5 | 2,756 | 1.013 (1.034) | 1.48 | 1.31 | 1.013 (1.04) |
| two indicators | 36,718 | 1.002 (1.004) | 1.20 | 1.18 | 1.002 (1.01) |
| slow feature | 22,585 | 1.003 (1.006) | 1.12 | 1.11 | 1.003 (1.01) |
| `1 + 0.05 v`, 0.95 | 118,867 | 1.000 (1.001) | 1.03 | 1.03 | 1.000 (1.01) |

"The fit without the feature" (a column of ones alone) is withheld on those rows
too. On the 1,000 rows after the build's own opening the two gates give the same
MSE to three decimals (1.000 to 1.004): the early start costs nothing later. The
first 100 rows the gate before served: median 1.000 to 1.016, worst seed 1.10.

### What the wait does buy: the row where a feature moves by its own size

Feature(s) `1 + s eps`, one of them stepping by 1 at row 400; error on that row, in
innovations, four seeds:

| | gate before | as built | prototype V |
|---|---|---|---|
| one feature alone, `s` 1e-4 or 1e-2 | opens 72; 0.0 to 1.5 | withheld to 2,775 | opens 72 to 108; 0.0 to 1.5 |
| two such, no constant, `s` 1e-4 | opens 62 to 93; **71, 171, 454, 628** | never opens | never opens |
| one beside a column of ones, `s` 1e-4 | never opens | never opens | never opens |

A lone carrier's error on such a row is bounded by the level's own standard error.
A split between carriers is not bounded by anything. Only the second is a fault.

### Under a `half_life` (AR 0.8 unless said; 12,000 to 20,000 rows)

| | gate before | as built |
|---|---|---|
| `1 + 0.5 v`, half-life 60 | every row from 99, MSE 1.012 | never served |
| the same, 80 | every row | 4% of rows, 127 turns |
| the same, 100 | every row, 1.007 | 69% of rows, 444 turns |
| the same, 120 / 150 | every row | 10 turns / none |
| `1 + 0.1 v`, 100 and 300 (and to 1,000 at AR 0.95) | every row, 1.001 to 1.007 | never served |
| a column of ones, to 700 (to 3,000 at AR 0.95) | never served | never served |
| `d = 1`, trend `0.1 (5e4 + t)`, 300 | never served | never served |
| the same, 800 | 26% of rows, 67 turns | 0.3% of rows, 1 turn |
| the same, 1,500 | every row from 140, 82 turns | 76% of rows (from 5,123), no turn |

As built `t`, `0.1 (5e4 + t)` and `0.1 (1e9 + t)` are row for row alike at each
half-life: the turns that came from the step's rounding are gone, as claimed. What
is left is the level's standard: a drift is not served at all under a half-life of
300 rows.

Prototype V: every case above served on every row (0 to 6 turns, all in the first
rows), MSE 1.001 to 1.012, and `t`, `0.1 (5e4 + t)` and `0.1 (1e9 + t)` row for row
alike.

### Not free of a shift beside a constant (in 2.2.0, untouched by 1133)

`y = 2 + 0.5 v + u` with features (ones, `c + v`): the same model and the same
predictions whatever `c`. Opening row at `c` = 0, 5, 29 deviations: 473, 2,397,
never in 30,000 (AR 0.5); 3,596, 5,394, never (AR 0.8). The constant's coefficient
is the intercept at `x = 0`, and it is held in innovations. Prototype V: 140 / 93 at
`c = 0`, 2,397 at 5 and never at 29, as today, since it still reads a coefficient
against a move of the feature by its own size (R2).

## The six questions

1. **The rule.** Right as the completion of 2.2.0's standard, and wrong in the
   standard. Scale-free: yes (unit test; exact and jittered constants open on the
   same row, `cliff.py`). Shift-free: no, beside a constant (above). The level check
   is needed (indicators) and sufficient in every case tried (several features,
   indicators, near-collinear, mean 0, a trend under `d = 1`). Not tried: seasonal
   `D`, moving-average terms. "A constant": at the start it is exact to the sums'
   rounding, sound. In the running gate `(kish + 1) 2^-52` is derived for a running
   mean of a true constant, sound for that; it is not the rounding of a trend's
   step, which is `(value/step 2^-52)^2 / 6` of its square. So a step stays "a
   constant" only to about 1.6e9 steps at a half-life of 20 and 1.4e10 at 1,500;
   past that nothing moves for the step alone, but a feature beside it changes unit
   and the level check comes on, and near the edge it can turn row by row. The test
   stops at 1e8. Epoch seconds at 1 s steps (1.7e9) sit at the edge for short
   half-lives. Under R1 and R2 there is no such decision.
2. **Cost and the default.** The gate now withholds fits that predict well (tables).
   0.1 is not the right level for a level read in innovations; it is right for what
   the prediction reads. A fully predictive criterion is a row's own leverage,
   `sqrt(psi' cov psi)`, read each row, as `ewridge`'s `max_error_inflation` does: it
   would withhold only the row that leaves the span and would end the shift
   dependence. That is a new gate and should wait for a later release as a task.
   R1 and R2 are the part of it that fits the present gate and should not wait.
3. **The cap.** No new reason: `not_identified` is the true cause, a split no cap
   cures would be misnamed, and `gmm` retired its cap reason for the same rolling
   buffer. The right cure is that an ordinary start not need more rows than the
   buffer holds: under R1 a column of ones at 0.95 opens at 162. A column of ones at
   0.95 never opens in 2.2.0 either. Smallest change if the build merges as it is:
   F4, a sentence where the reason is defined.
4. **`half_life`.** The two figures are right under the rule and tested. The rule
   also moves the gate's on-off band into ordinary half-lives and makes some never
   serve (table). Not right for a release that first ships `half_life` here.
5. **Saved models.** As described: a started 2.2.0 state goes on (no decay, the gate
   is never read), a waiting one keeps its rows and is held to the new rule; tests
   pass here. One difference from 1108: 1133 changes the documented rule (2.2.0's
   docstring says "standard deviation"), so it is tier (c), and by rule 5's letter a
   real alternative (a waiting 2.2.0 state keeping its reading, by a pin as 1062
   did) would be the owner's. I do not think it is a real alternative: it would keep
   the split hole for exactly those states. CHANGELOG matter, no numbered
   exception. Fixtures: no form is left unfrozen (the files' bytes did not change).
   What no current fixture holds any more is a decayed run (`xm`, `v2`) made by this
   build's own start: `sarima_decayed_started` is the only one, and it now comes
   from schema 75's file. `sarima_estimated_constrained` still starts from its
   stream, undecayed.
6. **Tests and CHANGELOG.** Both sides: yes. Fail before: the SARIMAX test 6 of 9 on
   the gate before; the builder's 82 of 84 mutants not rerun. The CHANGELOG's figures
   reproduce (72 to 365, 72 to 1,850, 710 to 3,596, never at 0.95). It is not plain
   about the cost, and one remedy is unsound (F1 to F3).

## Musts for the rework

- **R1. The level is held as the one-step prediction reads it**, in `fit` and
  `Run::gate`, whether or not a regressor is constant:
  `|A(1)/C(1)| sqrt(m' cov(beta) m / sigma2) <= max_se`, `m` the differenced
  regressors' means, `A(1) = (1 - sum phi)(1 - sum Phi)`,
  `C(1) = (1 + sum theta)(1 + sum Theta)`.
- **R2. Each regressor's coefficient is held in its root mean square, by what is not
  known of it once that level is given**:
  `sqrt(max(0, C_ii - (C m)_i^2 / (m' C m))) rms_i / sigma <= max_se`, `C = cov(beta)`,
  and plain `C_ii` where `m' C m` is 0. A regressor that is always 0 stays unread.
- **R3. No regressor is "the constant" in the gate.** `size`, `level_carrier` and the
  unit's use of `is_constant` go. Tests: an exact and a jittered constant open on
  one row; a trend's step at any values, alone and beside a feature, with and
  without a decay.
- **R4. The split stays withheld**, tested: two regressors `1 + 1e-4 eps` with no
  constant, and one beside a constant, `not_identified` through 3,000 rows, with the
  figure of the gate before in the CHANGELOG.
- **R5. SARIMAX** computes both quantities from its own covariance, as
  `test_second_opinion_sarima_level.py` does now; and the simulation's true level,
  for the MSE of the rows served.
- **R6. The CHANGELOG says what moves**: a start with a column of ones opens about
  25 times sooner than 2.2.0's (2,775 to about 100 at 0.8) and one at 0.95 opens at
  all; 1108's entry is rewritten with it. Rule 5: waiting states open sooner,
  started ones go on; say so, tier (c).

V is measured on the cases above only. It is not derived to the end and not
reviewed: moving-average and seasonal terms, `d` and `D` beyond one trend, several
targets, SARIMAX's agreement, a `C(1)` near 0. It needs its own build and review.

## Musts if merged as built instead (CHANGELOG.md, PLAN 1133's entry)

- **F1.** After the table add: "The rows now withheld were predicted well: over 16
  seeds a case, the squared error of the earlier gate's predictions on them was
  1.000 to 1.013 of the innovations' variance (worst seed 1.034), against 1.03 to
  1.48 for the last value. What the wait buys is the level itself, and a bound on
  the row where a feature moves by its own size: two features that each vary by one
  part in 10,000 about a mean, with no constant, opened at row 62 to 93 and were 70
  to 630 innovations off on the row one of them moved by 1; they now stay
  `not_identified`."
- **F2.** Replace "Raise `max_state_bytes`, raise `max_se`, or take the mean out of
  the feature." with "Raise `max_state_bytes`, or raise `max_se` (0.3 opened at row
  21 to 1,850 in these cases, within 1.3% of the innovations' variance at the
  median). Taking the mean out of the feature alone is no cure: the autoregression
  then carries the target's level (row 548, 10% worse than the innovations, at a
  level of 5 innovations)."
- **F3.** After "still is held as the constant it has become." add: "The gate reads
  Kish's count of the decayed rows, about 2.9 half-lives. Where that is under what
  the level needs (about `100 / (1 - phi)^2` rows for a feature that barely varies,
  2,500 at 0.8), no row is served, and near it predictions turn on and off: a
  feature of spread half its mean at 0.8 is never served under a half-life of 60
  rows, turns 444 times in 20,000 rows at 100, and is served on every row from 150."
- **F4.** `docs/OUTPUTS.md`, `sarima`'s `withheld_reason` row, and `max_se` in
  `_spec_sarima.py`: "A start is tried on the rows its buffer holds, at most its
  share of `max_state_bytes`. A fit those rows cannot identify to `max_se` stays
  `not_identified` however long the stream: raise `max_state_bytes` or `max_se`."

## Shoulds

- A decayed fixture case whose stream starts under the rule (features of mean 0, or
  a loose `max_se` as `sarima_estimated_constrained` has), so a decayed run made by
  this build's own start is frozen. Under R1 and R2 the two streams may start again
  by their saves; then drop `state_fixtures_parts/sarima_level.rs`'s override.
- A task for the per-row leverage gate of question 2.
- A task: a column of ones under a `half_life` to 700 rows (0.8), 3,000 (0.95),
  never serves. It ships first in 2.3.0 unless R1 lands.
- If as built: extend `a_running_mean_keeps_a_constant_one` to 1e9 and 1e10 beside a
  feature, to state where a trend's step stops being a constant.

## 1135

Sound. `v75/bank_window_lags_origin.rs` says it is the released 2.2.0 wheel's
(linux-x86_64); its bytes are schema 75 at both version marks with no pin key, and
the current file is 29 bytes longer, the pin's key and value. The wheel itself was
not rerun here. It is separable: `state_fixtures/v75/bank_window_lags_origin.rs`,
`state_fixtures_extra/window_lags_origin.rs`, `KEPT_COUNTS` (75, 93).

## For the owner

`sarima` holds back its predictions until its first fit is sure enough. One part of
that test asks that the series' baseline level be known to a tenth of a typical
one-step surprise; 2.2.0 applies it to a column of ones only, and this change
applies it to any features that carry the level. Knowing the level that well takes
thousands of rows (2,775 at an autocorrelation of 0.8; never, at the default memory
cap, from about 0.9 up; never under a short `half_life`), yet the predictions held
back meanwhile measure within about 1% of the best possible, because a one-step
prediction leans on the level only a little. Should `max_se` promise that the level
itself is pinned down (as built: safe, slow, sometimes never), or that predictions
are sound (the rework: a model with a column of ones would start about 25 times
sooner than 2.2.0's, and models whose features cannot be told apart stay held back
either way)? I recommend the second.

## Not checked

The released 2.2.0 wheel (the comparator is main at 750ed1d77). Seasonal orders,
moving-average terms, `D`, several targets, groups, weights, gaps on a clock.
Predictions more than one slot ahead after a gap, where more of the level is read.
The builder's mutants, the cost figures, `quick.sh --extended`, Windows, the oracle
grids. rheon-polars' fixtures. Whether `sarima_decayed_started`'s continuation
serves predictions. Seeds: 16 a case, 3 to 4 for the probes.

## Files (all in `/Users/hgilde/rheon/.claude/coord/fable-1133/`)

`sim.py`, `ana.py`, `ana2.py` (opening rows and MSE), `decay.py`, `margin.py`,
`trend.py` (`half_life`), `hole.py` (the move), `shift.py`, `cliff.py`, `cap.py`,
`centre.py`; their outputs in `out/*.txt`; `prototype-V.diff` (R1 and R2 as
measured), `proto_apply.py` (an earlier form that left the split open: 215 to 495
innovations beside a constant, in `out/hole_proto.txt`).

To rerun a script on the gate before, unzip
`.claude/coord/wheels/750ed1d770c86426a617df5b3192ac0a62cd3aa1-release/*.whl` and put
it first on `PYTHONPATH`; I removed my unzipped copy and the saved predictions
(`sim.py` writes them again, `ana.py` reads `out/old.npz` and `out/new.npz`). Slot 3
is clean at ccc106652 with that commit's extension built.
