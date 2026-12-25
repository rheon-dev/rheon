# PLAN 1133 and 1135 (not for merging)

1041, 1062 and 1108 were reviewed, found right, and are merged: this branch now stands on the merged code. Two things they leave are owed before 2.3.0.
Read PLAN.md's entries 1133, 1134 and 1135. The review's measurements on `sarima` are at the end of this file.

## 1. PLAN 1135, first: a file of schema 75 for `window_lags_origin`
Write `crates/rheon-polars/tests/state_fixtures/v75/bank_window_lags_origin.rs` with the released 2.2.0 wheel (you have it) from the current fixture's spec and stream, as
`v72/bank_window_within_embargo` was made, so its load through `pin_released` is held; the current file becomes what this build saves of that load. No other fixture may move. If the current file has to
change, say in the message exactly what in it changed.

## 2. PLAN 1133: `sarima`'s gate reads a level's coefficient in its regressor's spread
The rule, from the review: a regressor's unit is its deviation where a constant regressor is beside it, and its root mean square where none is; in `fit`, the size gate
and `Run::gate`; the state does not grow. First satisfy yourself that it is right, and say so with figures or bring back what is wrong with it:
- what "a constant beside it" means under `d` and seasonal differences, where a constant is differenced away and a trend's step is the constant;
- two regressors that together make a constant (a set of indicators that sums to 1): neither is constant, and the level is in both. The unit should come from what
  the regressor adds beyond everything else the model carries, or the message should say why the simpler rule is enough;
- a regressor of mean 0, or centred by the user: nothing should move beyond rounding, and a test holds it;
- a change of the target's and the regressors' units; both sides of every condition.
Measure how the opening row moves on ordinary streams (regressor of spread half its mean, one, twice; `max_se` 0.1 and the default), against the true coefficients: the
later opening has to buy a level that is known to `max_se`. Under a `half_life`: the flicker on a trend's step goes, a regressor that varied and then holds, a gap.
Saved states: a start still waiting is tried under the new rule, a started fit goes on; say what a 2.2.0 state does. Third opinion for the standard errors: statsmodels' SARIMAX.
No row count as a cure. 1134 (a constant whose coefficient is far under 1) is not part of this; if the same code cures it without moving other starts, say so and stop there.

Oracle hashes: say which grids ask to be rerun. Push at least every 30 minutes, `(wip)` until done; delete this file in the last commit, whose message starts "Done: 1133 and 1135" and says what
moves, what you ran and what you did not check. `quick.sh --extended` and the lints on that commit; Rust is 1.101.0 now. It is reviewed again before it merges.

---- the review's measurements ----

## 1108, `sarima`

### What is right

- The rule is a rounding bound, not a count: `about <= 2^-53 m2` is a relative
  deviation of 1.05e-8, free of the regressor's units and of the weights'
  scale. An exact constant passes it by eight orders (its `about / m2` is the
  square of the mean's rounding).
- 2.2.0 confirmed: 0.1 opens at row 72 and 0.3 at 162, where 1.0 and 0.25 open
  at 2,775 (seed 8) and 4,163 (seed 7). `6.7e-9` for 0.1 over 100 rows is right.
- The corrected mean is the constant to the bit, so a decayed run's
  `sq - mean^2` stays exactly 0 while the regressor stays (port, case A).
- A regressor past the bound keeps `sd` and `moments` to the bit: only the
  `is_constant` loop writes.
- Rule 9: the pass is under `sw > 0`; a buffer of weight 0 reads nothing.
- No conflict with the wave's `est/dg_tests.rs` (its constant is 5.0 at integer
  weights, exact before and after).

### What is not cured (all measured)

1. **A feature with a mean and a small spread, alone, opens as the fault did.**
   The gate has a cliff at the bound: under it the coefficient is read in the
   regressor's root mean square, over it in a spread that may be 1e-7 of it.
   2.2.0, AR(1) 0.8 about 0.5, `max_se` 0.1, the opening row:

   | feature | opens at | level's standard error there |
   |---|---|---|
   | 1.0 | 4,163 | 0.08 |
   | `0.1 (1 + 1e-9 eps)` (a constant by the new rule) | 243 on 2.2.0; as a constant after the fix (not built) | |
   | `0.1 (1 + 1e-7 eps)` to `1 + 0.1 eps` | 72 | 0.64 to 0.52 innovations |
   | `1 + 0.5 eps` | 72 | 0.18 |

   None of these rows moves in the fix. `sarima_units.py`: the spread reading
   passes at the first row tried, 20, where the level's own standard error passes at 2,509; the
   root mean square reading tracks the level's (0.637 and 0.637 at 72 rows,
   0.199 against 0.181 at a spread of half the mean) and joins the spread
   reading where the spread dominates (79 against 58 rows at twice the mean).
   From first principles the unit of a regressor's coefficient is what the
   regressor adds beyond the constants the model carries: its deviation where
   a constant regressor is beside it, its root mean square where none is.
2. **A trend's step under `d = 1` is a constant only while the trend's values
   are small beside its step.** The step's rounding is the trend's, so
   `about / m2` grows with the square of value over step: `0.1 (5e4 + t)`
   2e-23, `0.1 (1e8 + t)` 5.6e-17 (just under the bound of 1.1e-16),
   `0.1 (1e9 + t)` 5.3e-15, days from epoch seconds 1.9e-14. Past the bound
   2.2.0 opens at row 109 against 4,164, and the fix leaves it there. The
   CHANGELOG's sentence on trends is false past about 1e8 steps (M1). The
   unit rule of point 1 cures this too: a step with no constant beside it is
   read in its root mean square whatever its rounding.
3. **Under a `half_life` (question 5).** Port of the moments and
   `Run::gate`, half-life 1,500:
   - a constant from the start: read at its size on every row (cured);
   - the step of `0.1 (5e4 + t)`, from the fix's own start: read as rounding
     (1.4e-8) on 87% of 19,900 rows and at its size on 13%, changing 43 times.
     Where the level's standard error is past `max_se` (after a gap) the
     prediction is then served and withheld in runs;
   - a regressor that varied and then holds 0.3: read as a spread of 2.3e-7
     for ever, never at its size.

   **A task, not a cure now, and not a compensated mean.** A compensated mean
   would turn the last case from served to withheld some forty half-lives
   after the regressor stopped moving, which is the cliff of point 1 again.
   The unit rule cures the three cases for a regressor with no constant
   beside it and needs nothing in the state. It moves the opening row of
   every start whose regressor has a mean and no constant (56 to 251 rows at
   a spread of half the mean), so it wants its own build, oracle and review.
   It is owed before 2.3.0: `half_life` on `sarima` first ships there, and the
   flicker is a null pattern.
4. **A change of units: the constant path does not converge where the
   coefficient is far under 1.** A power of two has a spread of exactly 0 in
   2.2.0, so it runs the path the fix gives every constant (optimizer unit 1).
   Level 0.5, sigma 1, 6,000 rows:
   - constant `2^-70 .. 2^26` and `2^34 .. 2^70`: opens as 1.0 does;
   - constant `2^28 .. 2^31` (seed 8; `2^27 .. 2^33` at seed 7): never opens,
     `not_converged` on 1,800 to 5,900 rows;
   - the same with the target scaled by `2^-29`, `2^-30` at a constant of 1,
     and cured by scaling both (`y 2^-30`, `c 2^-30` opens at 2,775): it is the
     coefficient's size beside its unit.

   Cause: `garch/optim.rs` `curvature` steps by `1e-5 max(|theta|, 1e-2 unit)`,
   1e-7 at a unit of 1, 200 times a coefficient of 5e-10; the gradient's
   difference over that step is no curvature. 2.2.0 has it for exact
   constants, an intercept of 1 beside a target in small units among them.
   The fix brings every constant to it: one near 1e9 opened at 72 on an
   unknown level and now never opens. Neither is right; the second at least
   says why. Task T2, with the code below.

### Saved models (question 2)

A state 2.2.0 saved should take the corrected gate. Tier by tier: (a) holds,
no field moves or is read otherwise. A fit already started continues to the
bit, tier (b): without a decay the gate is never read again. A state saved
while its start waits keeps every buffered row and is tried under the
corrected rule, so where the fault reached it opens later (72 to 2,775): no
bound can state that, so it is said as tier (c) says, what continues and what
waits, which the CHANGELOG entry does. It is no change of definition (the
docs' rule is unchanged, the code did not keep it), and keeping the old gate
for an old state would mean opening on a level known to 0.6 innovations where
`max_se` asks 0.1: no real alternative, nothing for the owner.
`tests/test_released_state.py`'s policy says the same: a released file goes on
as this build's own. No frozen fixture reaches it (both crates' fixtures passed
on the builder's Linux run but `garch_figarch`, which fails at the base there
too; the Mac gate decides). **CHANGELOG entry only, no numbered exception.**

### Tests
