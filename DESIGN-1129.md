# PLAN 1129: a feature that had one value and then moves (design, not for merging)

For the coordinator's review. **Section 10, added after the design was sent, has a wider form that measured better and that I now recommend, and the one thing against it.** The rule of
sections 2 to 9 is what the branch builds until the review answers. The figures of sections 4 to 8 come from a prototype outside the tree, on `robust.rs` as it stood at bfa7f5c03; the
merged code differs from that in test hooks only.

**The cure is contained: about 40 lines in `robust.rs`, no state, no schema change.** I would take it into 2.3.0.

## 1. The cause

One stream, row by row: three features, `x0` is 0 for 1,500 rows and 1 after, effect 5, noise 0.5, the median, half-life 500, the default cadence.

| rows since `x0` turned on | slope of `x0` | band's variance of `x0` | cross-moment of `x0` | scale | |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0.0011 | 0.51 | the row is 5 off, outside the band |
| 100 | 0 | 0 | 0.13 | 0.64 | |
| 400 | 0 | 0 | 1.2 | 2.2 | |
| 537 | 0 | 0.0138 | 2.85 | 3.1 | one row falls inside the band |
| 542 | **209** | 0.0138 | 2.85 | 3.2 | the next solve |
| 702 | 4.3 | 0.0138 | 0.06 | 4.7 | |
| 800 | 5.0 | 0.23 | 1.15 | 4.0 | 97 rows in the band since |

**What holds the fit still.** A row outside the band goes into the cross-moment and not into the Gram. The band's rows all have `x0 = 0`, so the Gram has no spread in it, and a
column with none is left out of the solve: its slope is 0. The 1017 review says such a row steps 0. That is so under an absolute ridge or none, where the column is kept
and `nudge_movement` reads no bound. Under the default relative ridge and under `standardize` the column is left out of the leverage too. So the step is taken, bounded
as if `x0` had not moved, and it moves the intercept a little and the column's cross-moment.

**What throws it.** That cross-moment grows for as long as no row with `x0 = 1` is in the band. The scale is the median of `|e|`, so it reaches the size of the effect once
half the weight is on the new rows. The band then takes a first such row, the column gets a variance of 0.0138, and the next solve divides one by the other:
2.87 / 0.0138 is 209. With no half-life half the weight never moves within the stream, and the fit stays 5 off.

**What `huber` does that `quantile` does not.** Every row of `huber` enters the Gram, one far from the fit at the weight `cut / |r|`. So a column never has a cross-moment without
the variance beside it, and its first row already gives it a slope.

## 2. The rule

Let a feature *lack spread* where its variance in the band's Gram is exactly 0 (through the origin, where its mean square is). A row of weight above 0 *moves* it where its deviation
from the band's mean is not a rounding (`comp::resolved`) and would leave it a variance above 0 in the doubles. On a row that moves a feature that lacks spread:

1. The cross-moments of the features that lack spread are set to 0.
2. If the row is outside the band, it enters as a least-squares row at the check loss's secant weight, with its own target: `v = w s |psi(r)| / |r|`, target `y`.
3. In case 2 the target is solved on that row, alone, as after its refit (`resolve_target`): no other target moves, the level follows the solve, and the cadence is left as it stands. A row that is due a solve has that one alone.

Every other row takes the rules in place.

**Why this weight.** The nudge puts `w s psi(r) z` into the score. A row of weight `v` and target `y` puts `v r z` there, the same number: the score at the fit it was scored with does
not change. What is added is the curvature `v z z'`. It is the curvature of the secant parabola at `r`, whose minimum is at the row's own
target. So the row's fit moves toward its target and never past it.

**Why the module docs' case against secant weights does not reach it.** They refuse `psi(r)/r` as the weight of every row: it has no bound as `r` goes to 0, and it holds the fit
short of the quantile for good. Here `|r| >= h`, so `v` is less than twice what a row in the band weighs. And one row a feature takes it: from then on the feature has spread.
In the streams below it was met about once in each.

## 3. Both sides of each condition

- **The feature lacks spread, or has very little.** With a small variance the leverage is large, and the bound in place brings the row to its target and no further, almost
  wholly by that feature's slope. With none, a least-squares row alone in that direction does the same. The two sides do not meet: a row held by the bound leaves no curvature, and one that
  enters does (section 10).
- **The row moves it, or does not.** A row at the feature's old value says nothing of its slope, and its deviation is 0. It keeps the nudge, which reads the other features'
  leverage rightly. This is every row of a stream with a feature that never varies: no bit moves there.
- **Outside the band, or inside.** Inside, the row already enters the Gram. Only (1) applies, and in a stream run on this build the cross-moment is 0 there already, or a rounding.
- **A feature that varies.** Never touched. Two features that were equal and then part are not touched either: both have spread, and the ridge holds their difference.
- **Decay.** Mean-form moments keep the ratio of variance to mean square until it is lost to rounding, so a flag off for some half-lives still has spread and the bound in place
  serves it. **This was wrong in one respect**, found when the build was measured: the variance fades and is never 0 again, but the ridge comes to outweigh it. Section 10.

It is a condition on the Gram and the row. It counts no rows and has no tuned number.

## 4. What it does

The prototype against the code as it stands, on 12 streams a cell. Cells: quantiles 0.1, 0.5, 0.9 and 0.99; half-life 100 and 500 at the default cadence, 500 solved on every row and
every 50 rows, none solved on every row; effects 1, 5 and 50 at the median and 5 elsewhere: 30 cells a line. Errors are against the true quantile, noise 0.5. "Worst" is over
every row from 50 after the change; the other two are the median cell's.

| `x0` | worst, now | worst, new | rows 50 to 200, now / new | last 300 rows, now / new |
|---|---|---|---|---|
| turns on for good | 2.7e3 | 1.6 | 5.0 / 0.08 | 0.097 / 0.033 |
| 3.7, then starts to vary | 2.4e6 | 21 | 4.3 / 0.08 | 0.040 / 0.032 |
| 0.1, then 0.2 for good | 2.8e2 | 1.7 | 0.09 / 0.07 | 0.034 / 0.033 |
| on, off, then on | 2.0e2 | 1.0 | 0.09 / 0.04 | 0.042 / 0.031 |
| fires on 1% of rows | 50 | 50 | 0.11 / 0.05 | 0.092 / 0.030 |
| fires on 5% of rows | 52 | 50 | 0.32 / 0.05 | 0.30 / 0.032 |
| one row at 30, the target with it or not | 1.1 | 1.1 | 0.03 / 0.03 | 0.026 / 0.026 |

The 50 left on a flag is the first row it fires on at an effect of 50, which no fit can know. Solved every row, the median and half-life 500, effect 5: 242 before, 0.21 after;
`huber` on the brief's streams, 0.19. It holds under `standardize`, an absolute ridge and no ridge, and through the origin.

**Bits kept**: normal, heavy-tailed, always-constant (0.1) and parting features: 0 of 480 streams each moved, over five half-life and cadence settings, with and without an intercept
and `standardize`. **Bits moved**: a stream from its first row that moves a feature that lacked spread, whether that row is outside the band or, by a rounding, inside. Indicators that turn on
moved 330 of 480 streams, rare flags 372 of 480. These are common data, so `Moves: quantile.*` is a real move for people with flags, and the table is what they get for it.

**Cost**, as built: +0.4%, 0.6%, 0.3% and 0.2% of a row's instructions at 1, 5, 20 and 50 features (callgrind, a normal stream). The prototype read whether any feature lacks spread
once a solve and kept it, at 0.08% to 0.26%. That could part a loaded model from one that never stopped, since a variance can underflow between two solves. So the build reads it
on each row, from the state: outside the band where the solve left a column out or found none of its curvature, inside it where a slope is exactly 0 or the ridge is absolute. The extra solve comes once for each feature that turns on.

**No state**, and nothing grows.

## 5. Saved states

- Tier (a) holds: no field added, none read under another meaning.
- Tier (c): a change of definition. A state goes on to the bit until a row moves a feature that lacked spread. Every schema and both scales.
- *What restarts*: the cross-moment of a feature that lacks spread, at the first row that moves it. No row in the band ever moved that feature, so all that is in it came from rows outside,
  with no curvature beside it. This is needed: without (1), a state saved 200 rows after an indicator turned on, by the code as it stands, is thrown harder than before (to 670 at a
  half-life of 500, and 900 with none, where the old rule gives 243 and 5.5).
- With (1), states saved 20 and 200 rows after it: worst 1.6, against 446 under the old rule. Saved at 500 rows: at the median 2.9. At 0.9 and a half-life of 500 the throwing row
  has already entered by then, the feature has spread, and the state goes on as now (136 and 144). So does any state saved after the feature gained its spread: on a feature that starts
  to vary, saved 20 rows on, 9e2 at worst where the old rule gives 2e3.
- It needs the owner's yes, as 1017's did. The alternative is a mark in the state, which would keep the fault for old files.
- **Fixtures**: none moves, current or kept. rheon-core's pass on the prototype with the whole rule, but for `garch_figarch`, which fails on this box without it; its goldens and model
  contract pass too, and rheon-polars' 59 fixture tests.

## 6. Present tests that state the old rule

Of the core's 417 tests under `robust`, 414 pass on the prototype. Three hold what the rule changes, and would be rewritten to hold the new side:

- `a_nudge_along_a_feature_with_no_spread_takes_no_step` and `a_nudge_on_a_feature_without_spread_is_bounded_by_the_residual`: under an absolute ridge, that such a row moves nothing. They
  date from a bound with no curvature to read (G2, task 252), where the choice was no step or an unbounded one. Their point, that the row is not thrown past its target, stands.
- `a_place_never_seen_is_not_in_the_level`: the level takes none of the 20 rows after a feature goes from 0 to 1e6. It takes none of the first still. From the second on the fit has the
  feature, so those rows' residuals are the noise.

## 7. Tried and refused

| tried | why not |
|---|---|
| no step for such a row | never learns the feature: 5 off for 1,500 rows |
| the feature kept in the solve, held by the ridge alone | 7e5 off on a flag that fires on 1% of rows. It would also change which columns a saved band system holds, so states now valid would be refused as damaged |
| a least-squares row at the full weight `w`, or at a band row's `w / (2 w_h)` | cures it too, and is a little nearer where a feature starts to vary. But the row's pull grows with `\|r\|`. With 5% of targets 50 off, a rare flag whose first row is one of them is still 1.0 to 1.9 off at the end in the worst stream at the median, against 0.06 |
| (2) without the solve in (3) | at 0.99 and the default cadence the rows before the next solve, all 5 off, reach the level, which then serves 3.7 too high over rows 50 to 200, against 0.32 |
| (2) without clearing in (1) | throws saved states, above |

## 8. What it does not cure

- **A feature's first row is believed.** If its target is wild, the slope is wild until the next row that moves the feature: 51 off on a flag that fires on 5% of rows with 5% of targets
  50 off, where the code as it stands is 6.8 off at worst and never learns the flag. `huber` does the same on such streams (50).
- **A first row that moves the feature only a little** gives a slope of noise over that small step: the 21 in the table, at 0.99. A row inside the band has this today.
- **A feature seen rarely under a half-life short of its gap**: 4.3 off at a half-life of 20, 1.2 to 1.4 at 100 (5.0 before). The ridge is relative to all rows' spread, which each
  such row refreshes while none adds to the band.
- **At 0.99 the level** may still serve too high for some hundred rows (PLAN 1088, 1131).
- Of 1089, only the still feature is near this, and its own streams are not on this machine: to be run in the build.

## 9. The build, once reviewed

`robust.rs`: the condition and the three steps in `step_row_into`, one flag in `NudgeScratch`, the module docs ("Which rows are Newton's"); tests in a file of their own: the rule against
its definition through `crate::oracle`, each side of the four conditions, two targets where one turns on (the other keeps its bits), a save within the rows before and after, and a state that
holds a filled cross-moment; the brief's stream through the bank. `docs/models/regression.md`, a CHANGELOG entry with its Performance line, the text for saved states.

**If it is not taken**: until then, leave the feature out until it has varied, or start the model again (a new group or session) when it first moves. `huber` and `expectile` have no such fault.

## 10. A wider form, found while building

**What the rule above leaves.** A flag on 1 row in 200 at a half-life of 20 is 4.4 off at its own rows (5 is never learning it), and at 100 rows 1.2. Now and then the flag's row falls outside
the band by its noise. It then adds no curvature, while the gap between flags takes the spread down by `2^-10`. After two or three such rows in a run the ridge outweighs the spread, the
slope goes, and every later flag is outside for good. The variance is not 0, so the rule does not see it. The code before did the same, or worse.

**The form.** A row outside the band whose step would pass its own residual, `|step| u'A^-1 u > |r|`, is not cut to the residual. It enters at the secant weight and is solved on, as in (2) and
(3). A feature that lacks spread stays as in (1) to (3): it is the limit, with no leverage to read. The bound of task 1017 stays for the steps that are under this line one by one and
pass their target together.

**Why there.** `|step| u'A^-1 u > |r|` is `v h > 1`, `v` the secant weight and `h` the row's leverage over the band's weight: the row's own curvature is more than all the band has along it.
It is where the present bound starts to bind, so it brings no number. A row that has entered has `v h / (1 + v h) < 1` after it, so one like it does not fire next.

**Measured** on top of the rule as built, 12 to 40 streams a cell:

| | rule as built | wider |
|---|---|---|
| a flag on 1 row in 200, at the flag: half-life 20 / 100 / 500, the median | 4.39 / 1.23 / 0.26 | 0.40 / 0.29 / 0.19 |
| two features equal for 1,500 rows, then apart: worst | 187 | 2.3 |
| a feature starts to vary: worst | 21 | 2.0 |
| a shift of 100 deviations (1017): worst at 0.5 / 0.99 | 1.5 / 2.5 | 0.73 / 1.2 |
| a shift of 10,000: worst at 0.5 | 143 | 0.57 |
| heavy-tailed features, no change: mean error of the last 300 rows | 1 | 0.96 to 1.01, lower in 19 of 20 cells |
| normal features | 1 | 0.98 to 1.00 |
| a row's instructions at 1, 5, 20 and 50 features, over the code before | +1.3%, 1.3%, 0.7%, 0.4% | +1.1%, 0.7%, 0.0%, -0.1% |

It fires on 0 to 6 rows of a stream of 3,000. Without the solve on the row it is worse at 0.99 (9.4 after a shift of 100).

**What is against it.**

- **It moves a kept fixture, so it needs a numbered relaxation from the owner.** `v75/quantile_refit_done` parts at row 14 by 1.47e-2 of `1 + |frozen|`, past what the hundred-and-twelfth
  exception allows it. The test stops at the first, so there may be more. The current set is written the same. The goldens pass. The bank's fixtures were not run under it.
- **It moves ordinary streams.** Of 120 each: heavy-tailed 69 to 119 by half-life; normal 79 at a half-life of 20, 18 at 100, 5 at 500 and none without one.
- Its outputs after a shift are not 1017's, whose figures and text would be written again.

**Two features whose combination is new** (each moved before): the rule as built never meets them, and they are sound without it: 0.012 to 0.041 off at the median over the last 300 rows.

## Not checked

- The merged code under Rust 1.101: this box has 1.97.
- The 2.2.0 wheel's own states; those above are by the code as it stands.
- More than one target, uneven weights, a span refit: by reading only.
- macOS, Windows, and the Budgets run's own count.
