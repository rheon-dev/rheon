# PLAN 1129: a feature that had one value and then moves (design, not for merging)

For the coordinator's review. Nothing here is built on the branch. The figures come from a prototype outside the tree, on `robust.rs` as it stood at bfa7f5c03. The merged
code differs from that in test hooks only.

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

Let a feature *lack spread* where its variance in the band's Gram is not usable (`variance_is_usable`; through the origin, where its raw second moment is 0). A row of weight above 0
*moves* it where its deviation from the band's mean is not a rounding (`comp::resolved`). On a row that moves a feature that lacks spread:

1. The cross-moments of the features that lack spread are set to 0.
2. If the row is outside the band, it enters as a least-squares row at the check loss's secant weight, with its own target: `v = w s |psi(r)| / |r|`, target `y`.
3. In case 2 the target is solved on that row, alone, as after its refit (`resolve_target`): no other target moves, and the cadence is left as it stands.

Every other row takes the rules in place.

**Why this weight.** The nudge puts `w s psi(r) z` into the score. A row of weight `v` and target `y` puts `v r z` there, the same number: the score at the fit it was scored with does
not change. What is added is the curvature `v z z'`. It is the curvature of the parabola that touches the check loss at `r` and lies above it, whose minimum is at the row's own
target. So the row cannot be thrown past it. The refit already takes this row in the same case (`band_misses_active_feature`, `Pass::Majorize`).

**Why the module docs' case against secant weights does not reach it.** They refuse `psi(r)/r` as the weight of every row: it has no bound as `r` goes to 0, and it holds the fit
short of the quantile for good. Here `|r| >= h`, so `v` is less than twice what a row in the band weighs. And one row a feature takes it: from then on the feature has spread.
In the streams below it was met about once in each.

## 3. Both sides of each condition

- **The feature lacks spread, or has very little.** With a small variance the leverage is large, and the bound in place brings the row to its target and no further, almost
  wholly by that feature's slope. With none, a least-squares row alone in that direction does the same. So the two sides meet: in both, the first row is met by the feature's slope.
- **The row moves it, or does not.** A row at the feature's old value says nothing of its slope, and its deviation is 0. It keeps the nudge, which reads the other features'
  leverage rightly. This is every row of a stream with a feature that never varies: no bit moves there.
- **Outside the band, or inside.** Inside, the row already enters the Gram. Only (1) applies, and in a stream run on this build the cross-moment is 0 there already, or a rounding.
- **A feature that varies.** Never touched. Two features that were equal and then part are not touched either: both have spread, and the ridge holds their difference.
- **Decay.** Mean-form moments keep the ratio of variance to mean square until it is lost to rounding, so a flag off for some half-lives still has spread and the bound in place
  serves it. A flag off for so long that it lacks spread is new again.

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

**Cost**: +0.08%, 0.10%, 0.26% and 0.24% of a row's instructions at 1, 5, 20 and 50 features (cachegrind, a normal stream). Whether any feature lacks spread is read once a solve and
kept beside the nudge's working space. That is not state: it is read from the Gram, and a loaded model reads it again. Only where one does is the row looked at. The extra solve
comes once for each feature that turns on.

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
- **At 0.99 the level** may still serve too high for some hundred rows (PLAN 1088, 1131).
- Of 1089, only the still feature is near this, and its own streams are not on this machine: to be run in the build.

## 9. The build, once reviewed

`robust.rs`: the condition and the three steps in `step_row_into`, one flag in `NudgeScratch`, the module docs ("Which rows are Newton's"); tests in a file of their own: the rule against
its definition through `crate::oracle`, each side of the four conditions, two targets where one turns on (the other keeps its bits), a save within the rows before and after, and a state that
holds a filled cross-moment; the brief's stream through the bank. `docs/models/regression.md`, a CHANGELOG entry with its Performance line, the text for saved states.

**If it is not taken**: until then, leave the feature out until it has varied, or start the model again (a new group or session) when it first moves. `huber` and `expectile` have no such fault.

## Not checked

- The merged code under Rust 1.101: this box has 1.97.
- The 2.2.0 wheel's own states; those above are by the code as it stands.
- More than one target, uneven weights, a span refit: by reading only.
- macOS, Windows, and the Budgets run's own count.
