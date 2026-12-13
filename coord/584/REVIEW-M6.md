# REVIEW-M6: `sgd`, `pa`, `ftrl` (rheon main 3d174eac1)

Read: `crates/rheon-core/src/sgd.rs` (all 4,294 lines), `sgd/variants.rs`, `warmup.rs`, `sqsum.rs`, the `pa.rs` and
`ftrl.rs` diffs since v2.0.0 with the steps they sit in, `sgd/weight_unit_tests.rs` and the lanes test in full, the
other sgd test modules by name and by the cases a finding turns on, `rheon-polars/src/stream/model_cfgs.rs::sgd_model`,
`python/rheon/_spec_gradient.py` (all), the `ftrl`/`pa` builder text for the new options, `tests/test_regression_variants.py`,
`test_second_opinion_gradient.py`, `test_river.py`, `test_convergence_equivariance.py`'s grids, the fixtures' cases, the
MODELS rows and the CHANGELOG entries. No build was run (the brief). Numbers below marked *longhand* come from two
scripts in `.claude/coord/584/M6-evidence/` (`late_feature.py`, `scaler_unit.py`), each a transcription of the module
docs' equations and of `Warmup::read` / `scaler_decay` / `EwDiag::including_at`, run with `uv run python -I`.

## Verdict

The arithmetic of the three models is sound where it was tested: the lanes mirror the scalar loop operation for
operation, the new variants (`l1`, `optimal`, `invariant`, `average`) match scikit-learn's formulas, the state layouts
round-trip, hard rules 2, 3, 8 and 9 hold on every path I read, and C1's floor does what it claims on gaps and on
weights scaled uniformly. Two things are not right. First, a constant-rate step under `standardize` still overshoots
without bound on a feature whose spread starts (or resumes) after the warm-up, at half-lives of a few hundred rows or
more, and the gate that exists to catch that cannot see it because its own bound caps the gains at the neutral value:
predictions 19 target spreads off go out with no `withheld_reason`. Second, C1's "one row's weight of the stream" is
frozen at the warm-up's rows and is a size-biased mean, so it is not the stream's unit once a heavy row lands in the
warm-up or the weights' level moves; `ftrl(standardize=True)`, which reads every row at it for good, then standardizes
each row mostly against itself. The +10.3% sign-off is honest about where the instructions went, and each of the three
fixes buys the property it names, but about half of what they cost on the benchmark's path is work whose answer no
longer changes after the first rows, and the scaler's moments are formed twice a row; four bit-identical recoveries are
listed under M6-6. The step now exists in three hand-synchronised copies in `sgd` and two in `pa`, with no test holding
them equal.

Counts: BUG 3, PRINCIPLE 6, TEST 4, DOC 3, USER 0.

## Findings

### M6-1 (BUG) A feature whose spread starts after the warm-up throws a shared-rate fit, and the gate cannot flag it

`sgd.rs:2694-2712` and `:2798-2815` (the row's scale), `:1813-1831` (`step_mapped`), `:715-722` (`StepGain::bounded`);
docstring `python/rheon/_spec_gradient.py:765-774`.

What is wrong. Once the fit is held in the caller's units, slot `i`'s step is `−lr·g_i / s_i` with `s_i` the scale of
the moments that include the row. For a feature with no spread in the scaler's memory (constant since the stream began,
or held for many half-lives so its centred sum decayed to nothing), the row's own deviation is all the variance there
is: `v = a·b·d²`, so `z_i = sqrt(a/b)` whatever `d` is, which is `sqrt(λW/admit)`, the bound the docstring quotes as a
protection. At a half-life of 20 rows that is 5.3 and harmless. At 1,000 rows it is 35.5, the step's gain
`q = lr·|z̃|²` is 12.6, and the rows after it have `q ≈ lr·W/n` for the feature's `n`-th active row, above 2 for the
first `lr·W/2` of them. The warm-up does not help: it is one count for the whole scaler, long switched.

Failure scenario (*longhand*, `late_feature.py`): two features, `x1 ~ N(0,1)`, `x2 = 0` for 3,000 rows and `N(0,1)`
after, `y = x1 + x2 + 0.1ε`, squared loss, constant rate 0.01, `standardize`, unit weights.

| half-life | `z2` on its first active row | gain `q` | slope after that row (truth 1) | largest slope | squared error, its first 50 rows (target variance 2) | rows the gate withholds |
|---|---|---|---|---|---|---|
| 20 | 5.3 | 0.30 | 0.28 | 1.01 | 0.22 | 0 |
| 300 | 20.8 | 4.3 | 4.05 | 4.05 | 0.21 | 0 |
| 1,000 | 35.5 | 12.6 | 11.8 | 54.6 | 377 | 0 |
| inf | 54.8 | 30.0 | 28.1 | 126 | 2,090 | 0 |

The gate withholds none of it: `bounded` enters every gain past `max(2, 4·mean)` at 2, where it adds 0 to the margin,
and the mean (0.03 at rest) cannot rise fourfold a row from a memory of 145 rows. That is the documented "price" of the
bound, but here the rows it lets through are the unstable ones. Realistic inputs: a rolling feature filled with 0 over
its first window, an indicator that first fires late, a halted instrument or a held sensor value, a group whose feature
is constant for its first rows, all under a long or infinite half-life.

First principles. The defect is the step, not the scale: a step with `q > 1` moves its own row's prediction past the
target, and with `q > 2` leaves it further off than it found it. No estimate of the scale's reliability removes that
(the `n`-th active row still has `q ≈ lr·W/n`). A step that cannot overshoot its own row does. Two forms, both in the
longhand: the row's rate capped so that `q ≤ 1`, `lr_row = min(lr, 1/(w·c·|z̃|² + l2))`, which is the normalized-LMS
step on a wide row and the plain step, to the bit, on every row with `q ≤ 1`; or Karampatziakis and Langford's factor
`−expm1(−q)/|z̃|²`, already implemented as `invariant`. Either holds the slope within 1.12 and the first-50-row error
at 0.06 at every half-life in the table.

Fix. Cap the shared-rate row's rate at `1/(w·c·|z̃|² + l2)` under the squared and Huber losses (and with `c` the
curvature under Poisson and logistic); a stream none of whose rows has `q > 1` keeps its bits. With `q ≤ 1` on every
row, `q² ≤ q < 2q`, so the gate's criterion cannot fire and `StepGain`, its rest and its probes can go for those
losses, the `unstable_rate` reason replaced by a count of capped rows; the price is forming `|z̃|²` on every row, the
0.7 of 36 ns task 314 measured. Add the table's stream as a test.

### M6-2 (PRINCIPLE) C1's unit of weight is frozen at the warm-up and size-biased; `ftrl` reads every row at it for good

`warmup.rs:154` (`row_weight`), `:182` (`read`), `:198` (`read_in_moments`); `sgd.rs:2563-2573` (`scaler_decay`);
`ftrl.rs:573`, `:689`. The user's decision: rule 5's twenty-third exception, "rule A".

What is wrong. `ŵ = Σw²/Σw` over the rows up to the switch is (a) frozen there and (b) the weight-weighted mean of the
weights, which the heaviest row dominates. It is "one row's weight of the stream" only while the weights' level does
not move and no row is far heavier than the rest. Where it is not, the row is read at a weight that is not the share
its update gives it, which is the defect C1 set out to remove.

Failure scenarios (*longhand*, `scaler_unit.py`; one feature, half-life 20, 20 seeds, medians; at unit weights a row
is a 0.034 share of the moments it is read against, `max|z|` 2.77, the switch on row 22):

| stream | what the read does |
|---|---|
| one row of weight 100 as the 6th row, the rest 1 | the switch moves to row 379; until then every row is read at between 22 and 94 and is a 0.52 share of its own moments, `max|z|` 1.96 |
| the same at weight 1e4 | no switch in 1,500 rows; share 0.65, `max|z|` 0.73; the floor holds the scaler's weight at 4,950, so it never forgets that row |
| `ftrl(standardize)`, weights 1 for 200 rows, then 0.01 | every later row is a 0.51 share of its own moments for good, `max|z|` 0.91: the fit runs on a soft sign of each feature. This is the "weights falling 100-fold" case C1 measured at 4,176 for `sgd` and fixed there by `min(ŵ, w)`, which `read_in_moments` cannot use |
| `sgd`, the same weights, held | the floor `ŵ = 1` keeps the scaler's weight at 1.01 where its decay asks 0.29: a memory of 101 rows for a half-life whose memory is 29 |
| weights rising 100-fold after the switch | the floor is 1/100 of a row, so the protection across a gap is back to what it was before C1 |

`weight_unit_tests.rs` covers falling weights for `sgd` and `pa` only, on stationary features where a longer scaler
memory helps, a spike one row in 100 as a median over seeds (so the seeds whose spike falls in the warm-up are outvoted),
and no `ftrl` case.

First principles. Two different questions were given one answer. *When are the moments reliable* is Kish's count, and
a heavy row rightly delays the switch. *What share will a row be* is the expected weight of the next row over the
history's, and the expected weight of a row is the mean weight a row, not the size-biased mean. Kept as `W/N` with `N`
a count of the weighted rows decayed exactly as the scaler's `W` is, it is unchanged by a gap and by a zero-weight row
(both sums take the same factor), exactly 1 at unit weights (so unit-weight streams keep their bits), exact under a
power of two, and it follows the weights' level. In the longhand it gives a share of 0.034 in every row of the table,
and the scaler's weight returns to its decay's own (29.4, 0.294).

Fix. Keep Kish's count for the switch; read `ŵ` as the scaler's `W/N` (one more decayed double beside `w_sum`, a
multiply-add a row, a layout change with its fixtures), in `read` and `read_in_moments` alike. Weighted states move;
this replaces the twenty-third exception's rule rather than adding to it.

### M6-3 (BUG) The warm-up's threshold sits on a value Kish's count takes exactly, so rounding picks the switching row

`warmup.rs:212` (`count() >= WARMUP_ROWS`), `sgd.rs:3987` and `:3414`, `:2028` (`count() <= WARMUP_ROWS`); admitted in
`sgd/weight_unit_tests.rs:15-17`.

At constant weights the count is the row number, and `(Σw)²/Σw²` rounds either side of 22 on row 22. Computed for
constant weights 0.01 to 4.99 in steps of 0.01: 209 of 499 switch on row 23, among them 0.05, 0.1, 0.2, 0.3 and 0.7,
where weights of 1, 2.5 and 3 switch on row 22. So a stream at a constant weight of 0.1 is not the fit of the same
stream at 1 by one warm-up row, and the level's "young" test moves the same way. The test file works around it by
using powers of two. First principles: a threshold must not sit on a value the statistic attains; any value strictly
between 21 and 22 gives the same row at every constant weight and moves no unit-weight stream. Fix: compare against
21.5 (`count() > 21.5`, `count() <= 21.5` for the level), and hold constant weights of 0.1, 0.3 and 0.7 to the
unit-weight switch row in a test.

### M6-4 (BUG) `sgd` and `pa` load sums no stream writes, which STATE-3 refused in `ftrl`

`sgd.rs:1623-1650` (`check_loaded`), `pa.rs:958-1010`.

STATE-3's batch refuses `ftrl`'s negative or non-finite `n`, `w_sum` and `w_target` (`ftrl.rs:730-743`, the check at `:734`). The twins
load: `sgd`'s AdaGrad sums `g2`, `w_sum`, `w_target`, `sig2`/`wsig` and the `Level` sums (only `w2_scale` is checked),
and `pa`'s `w_sum` and `w_target`. Scenarios: a NaN in `g2` makes `sums[i] + g²` non-finite on every row, so the step
is refused for good and the model never learns again, with no notice; a negative `g2` reads `sqrt` as NaN and
`adagrad_step` returns 0 for that slot until the sum climbs back; a NaN `w_target` fails `>= min_weight` for ever. Fix:
hold each to finite and at least 0 in `check_loaded` and `Pa::restore`, with the `state_3_*` tests the batch gave the
others.

### M6-5 (PRINCIPLE) The level's "larger of the two gains" compares a share with a rate, and picks the smaller at weights other than 1

`sgd.rs:3983-3987` (and `:3410-3414`, `:2024-2028`); the module docs `:200-220`.

`above = w/W > lr` compares the running mean's gain `w/W` with `lr`, but the gradient's gain on the intercept is
`lr·w`. The rule the docs state ("the larger of the two gains", `holt`'s) is `w/W > lr·w`, that is `lr·W < 1`. The
repo's own test shows the gap (`target_spread_tests.rs:650`, weights of 2, rate 1/32): at the tie the two steps are
`−d/32` and `−d/16`, so on rows 17 to 31 the mean's step was taken while the rate's was up to twice as large. At a
constant weight of 1/8 the switch on row 100 drops the intercept's gain eightfold. Fix: `above = lr_row * lv.w < 1.0`.
It is also cheaper: no division on the row unless the level's step is taken (M6-6). Weighted streams move at the rows
between the two rules; unit-weight streams move only where `1/n > lr` and `lr·n < 1` round apart.

### M6-6 (PRINCIPLE) The sign-off: each fix buys its property, and four bit-identical recoveries were not tried

`budgets.toml:2931-2935`; `sgd.rs:3808`, `:3826-3836`, `:4149-4151`, `:3979-3990`; `warmup.rs:154-190`;
`sqsum.rs` (`add`, `count`, `per_weight`).

Judged by reading; nothing here is measured, and each recovery should carry its count before it lands.

1. **C1 (1c53d7838), "a division a row".** It buys what it claims on gaps (the `sqrt(2)·lr` bound, the floor composing
   across zero-weight rows) and on uniformly scaled weights; see M6-2 for where the unit itself falls short. The
   division is `Σw²/Σw` of two sums that stop moving at the switch, recomputed on every row for good, with
   `per_weight`'s three branches. Cache it beside `switched` (a skipped field set at the switch and on load): the same
   bits, no division on a held row.
2. **The 578g batch.** REG-9's AdaGrad bound is not on the benchmark's path (a constant rate). REG-12's power-of-two
   Kish sum is, through `Level::learn` and `Level::count` on every learned row of every target for good. What it
   protects is weights below about 1e-154, where a shared-rate `sgd` and `pa` learn nothing in any case (their steps
   are proportional to `w`), so on this path it buys a correct count for a fit that does not move. The level's question
   is settled early: with M6-5's rule `lr·W < 1` is false for good once false (`W` only grows), and the count passes 22
   once. Latch it (a level that is done costs one predictable branch), and the two divisions and the scaled add leave
   the row.
3. **a287dd58 (REG-7, COV-4).** REG-7 is real (a mean at 1e18 read a row at 1 as 0 after a forgotten history) and is
   one compare a row in `EwDiag::update`. COV-4's guard in `sqsum::add`, `held >= MIN_POSITIVE || q == 0`, protects a
   decayed sum; `Level` and `Warmup` pass `lam = 1`, where it cannot fail on a normal sum. An undecayed entry point
   drops it from `sgd`'s row.
4. **Not in the sign-off: the scaler's moments are formed twice a row.** `standardize_row` forms each feature's new
   mean pair and centred sum to read the row, and `EwDiag::update` forms them again to learn it. By `ewdiag.rs`'s own
   contract ("what this reads is to the bit what `update` leaves") they are the same bits whenever the row is admitted
   at its own weight, which is every row of a unit-weight stream, before the switch and after. Keeping the low part and
   the unclamped centred sum the read formed (two more stores a lane) makes the update a copy on those rows. That is a
   whole pass over the features, larger than any of the three items above.

### M6-7 (PRINCIPLE) Three copies of the step in `sgd`, two in `pa`, and a 260-line mirror the cap does not need

`sgd.rs:3742-4199` (`step_into`), `:3234-3712` (`step_with_variants_into`), `:1917-2180` (`span_row_delta`),
`:2914-2961` (`admit_span_refit`); `pa.rs:521-680` against `:693-895`.

`span_row_delta` re-derives, read-only, whether each target's step will be taken, so that the span refit's byte cap is
exact when a step is refused. The exactness buys nothing: `upper` (`:2931-2942`) is already an upper bound, since a
refused candidate ages (at most 32 bytes) where it would have been charged a row (at least 40), and the cases differ
only on a row whose gradient is not finite. Admitting by `upper` alone is as deterministic, fires at most one row
early on such a row, and removes the mirror with its 1,000 lines of mutant tests (`sgd/mutant_tests.rs:267-1282`) and the standing risk that a change to
the step is not mirrored. `step_with_variants_into` and `pa`'s `step_with_avg_into` repeat their main steps in full
for a flag; I compared them line by line and found them equal today, but nothing holds them so (M6-10). Fix: admit by
the upper bound; fold `average` into the main step behind one cold call after the targets' loop, as `update_avg`
already is.

### M6-8 (PRINCIPLE) The refit's ridge is in the caller's units without `standardize`

`sgd.rs:786` (`REFIT_RIDGE`'s own doc), `:2233-2237`.

The constant's doc records that a ridge of `1e-6` in the caller's units "shrank a feature whose spread is near `1e-3`
to about half its slope, and one near `1e-4` to a hundredth", and the fix was applied only under a scaler: without one
the ridge is still `1e-6` on each slope. So `sgd(loss="huber", standardize=False)` on a feature in thousandths refits
its first 500 rows to half the slope. The refit holds the rows, so it does not need the model's scaler to know their
scale. First principles: a ridge that is there for the solve's conditioning is relative to the system it conditions.
Fix: scale it by each column's own weighted variance over the buffered rows, with or without `standardize`, which also
makes the refit equivariant to a feature's units in both cases.

### M6-9 (PRINCIPLE, lens 6) Two row counts decide early-data behaviour

`rheon-core/src/huber_refit.rs:103-122` as `sgd_model` reads it (`model_cfgs.rs:2051-2058`); `warmup.rs:46-68`.

`huber_refit_rows` defaults to `max(500, 10·features)` and to off past 100 features: a count chosen on 40 seeds at
20% outliers (its doc gives the 200/500/1,000 comparison and "the user's choice"), which is the pattern the
2026-11-22 rule names. The condition it stands for is that the buffered rows determine the Huber fit: for instance
the refit's coefficient standard errors against the residual scale, or two successive refits agreeing. It is shared
with `huber`, so this is a pointer for M19 and X2 rather than a fix here. The warm-up's 22 is on firmer ground (a
relative error of 0.3 in a variance over `n` normal rows), but the derivation assumes normal features: at a kurtosis
`κ` the relative error is `sqrt((κ − 1)/n)`, 1.15 at `κ = 30` and `n = 22`. The data-driven form is the Kish count of
the variance's own terms, `(Σw d²)² / Σ(w d²)²`, per feature, one more sum each; with M6-1 fixed a poor early scale no
longer throws the fit, which lowers the stakes of the count.

### M6-10 (TEST) Nothing holds the duplicated steps to one another

`tests/test_regression_variants.py:634` checks only that the defaults do not enter the variant path. Missing: a core
test stepping `Sgd { average: true }` beside the same cfg without it and asserting the live `beta`, `g2`, scaler,
warm-up, `sig2`, gains and level equal to the bit on every row, across the warm-up, the held path, a constraint,
AdaGrad, a Huber refit and a zero-weight row; and the same for `Pa`. That is the test that would catch a change made
to one copy of the step.

### M6-11 (TEST) The weights' level moving, a heavy row in the warm-up, and `ftrl` under any weights

`sgd/weight_unit_tests.rs`, `ftrl/standardize_tests.rs:189`, `tests/test_convergence_equivariance.py:659`.

No test has weights that rise, a heavy row placed inside the warm-up (the spike test's median hides it), or
`ftrl(standardize=True)` under uneven weights beyond "predict equals step": no power-of-two scale test, no twin after
a gap, no falling weights (M6-2's table). `ftrl` with `standardize` is also absent from the `X_SCALE` grid, the test
that a standardized fit is the same bits under a power of two a feature, which is the property the option exists for.

### M6-12 (TEST) The mapped variant step has no oracle, and the variants' state forms are thin

`sgd/variants.rs:365-535`; `tests/test_regression_variants.py:439`, `:565`; `rheon-core/tests/state_encoding.rs:1285`;
`rheon-core/tests/cases/mod.rs:5426`.

Every scikit-learn comparison of `l1`, `optimal`, `invariant` and `average` runs `standardize=False,
fit_intercept=False`, so `step_mapped_variant` (the default `standardize=True` past the warm-up, with the intercept's
shift and the level) is reached only by a CLI smoke case. A longhand in `tests/mapped_step.rs`'s style (the direct
variant step on the longhand-standardized row, mapped by the row's `m_i`, `s_i`) would hold it. The round-trip loop
steps 15 rows, so no variant state is saved past the switch; the one fixture combines all four options, so `l1` under
AdaGrad (the per-coordinate `u`) and `average` alone (`enet` absent) are forms no fixture freezes, against rule 5's
"every form a layout can take".

### M6-13 (TEST) Cases for M6-1 and M6-3

A feature with no spread until after the switch at half-lives of 300, 1,000 and infinity (M6-1's table, today's
numbers as the failing baseline), and the switch row at constant weights that are not powers of two (M6-3).

### M6-14 (DOC) Two statements about the scaler are not what the code does

`CHANGELOG.md:4126-4130`: "makes the fit invariant to the scale of the weights". Only the scaler's read is; a
shared-rate step is `lr·w·d·z` and `pa`'s is `min(w, 1)·τ`, both in the weights' own units (the test at
`weight_unit_tests.rs:190` says so of `pa`). `python/rheon/_spec_gradient.py:770`: the standardized value is "at most
`sqrt(weight_sum / w1)`". Once held the row is admitted at `min(w1, w)`, so the bound is `sqrt(λW / min(w1, w))`,
larger for a light row, and `W` is the scaler's weight under its floor, not `weight_sum`. The paragraph should also
say that the bound is attained by a feature with no spread before the row (M6-1), since it reads as a protection.

### M6-15 (DOC) `ftrl`'s reason for staying in standardized coordinates

`ftrl.rs:121-124`, `python/rheon/_spec.py:3147-3150`: the fit is not moved to the caller's units "because `l1` would
then act in those units again". `sgd`'s own `l1`, added in the same release, is held in the caller's units and acts on
`s_i·b_i` through the row's map (`variants.rs:418`), so the stated reason does not hold. The real one is that FTRL's
weights are a closed form of its sums `z`, `n` with no held iterate to map. The text should say that, and say beside
it that the cost named there (predictions moving with the moments under a finite half-life) is the one `sgd` measured
at 248 noise variances before its fit was held.

### M6-16 (DOC) `schedule="optimal"` and the variants' update

`python/rheon/_spec_gradient.py:186-190`, `:378-383`. The table gives Bottou's formula but not its size: at
`alpha = 1e-4` the first rate is 10, past the stability bound of any fit, so under the gate predictions are withheld
for about `1/(alpha·bound)` rows (38,000 at five features). And *The update* gives `g_i = d·z_i·w + l2·b_i`, clamped,
for every configuration; with `l1`, `optimal` or `invariant` the clip is on the loss's gradient alone and `l2` is the
factor `max(0, 1 − lr·l2)` (`variants.rs:289-308`), as scikit-learn's is. `l1`'s entry should say it acts on the
standardized slope under `standardize`, as `l2`'s does.

## Checked and found sound

- The AVX2 lanes (`sgd.rs:2749-2847`) against `Including::moments_of`, `comp::add`, `clamp_rounding`,
  `variance_is_usable` and `deviation_of`, operation for operation, tail included; the `FORGOTTEN` guard sends the
  rows the lanes do not handle to the loop; mutant tests cover each side of `SMALL_SHARE` and the scale choice.
- `dot`'s fixed eight-lane order; `slopes_stepped` and `slopes_usable` give the short-circuit verdict.
- Hard rule 2 on every path (prediction, then scales, then step, then scaler, then refit); the row's features in the
  scaler are not a leak. `predict` reads what `step` reads before the switch (`read(INFINITY)` and `read(w)` agree
  there) and no moment after it.
- Hard rule 8: `n_eff` is `w_sum` before the row's decay; each target's own weight gates it; a refused label
  carries no weight.
- Hard rule 9: a zero-weight row moves no level, warm-up count, step counter, average or refit row; the floor
  composes across zero-weight rows (`max(λaλb·W, min(W, floor))`, checked by hand); `inv_scaling` reads `λ·W`.
- Hard rule 5 mechanics: `SgdCfg`'s and `Sgd`'s trailing optional fields are written in the order they are read, the
  base counts (19, 14) are right, `PaCfg.average`, `Pa.avg`, `FtrlCfg.standardize`, `Ftrl.scaler`/`warmup` are each
  last, and `SgdExtras` always writes its three fields.
- `optimal_rate` is scikit-learn's (`typw`, `optimal_init`, with `max(1, dloss(−typw, 1))` equal to 1 for every loss
  here); `tsuruoka_clip` and the `u`, `q` bookkeeping are Tsuruoka et al.'s and scikit-learn's; `invariant_scale` is
  Karampatziakis and Langford's for the squared loss, with the intercept inside `|z̃|²`; `AvgState` is the uniform
  average at no decay and counts a row of weight 2 as two iterates, consistent with importance weights.
- The mapped step's algebra, `x̃ᵀΔb = zᵀΔβ`, in `step_mapped`, `step_mapped_variant` and `pa`'s.
- `span_row_delta` agrees with the step on every branch today (level's first row, variants, held, AdaGrad's decayed
  sums); the finding is that it need not exist.
- `ftrl`'s overflow guard bounds every `|g_i|` in the update's own order, and the bound on `n` includes the decay owed.
- Validation: every new option is refused where it does not apply, in Rust and in the builder; `optimal` refuses an
  explicit rate and a zero penalty.
- Lens 7: every data-dependent part of the three states is bounded by shape, by `huber_refit_rows` (at most 2^20, under
  `refit_budget`) or by `max_state_bytes`; the cumulative `u`, `q` grow in value, not in size.
- No plan, task or record reference in the three builders' docstrings or in `validate`'s messages. `libm` and `pulp`
  were dependencies at 2.0.0; nothing new is linked.

## Pointers for later parts

- X2 / M19: `huber_refit_rows`' default (M6-9). M9 (`sqsum`): the undecayed entry point (M6-6, item 3).
- X4: `CHANGELOG.md:4128` (M6-14).
- `sgd`'s `inv_scaling` rate and its Poisson and logistic links still call the platform's `powf` and `exp`
  (`sgd.rs:3878`, `:1523-1529`) where `Decay::factor` and `invariant_scale` now call the `libm` crate; moving them would
  make those states the same bits on every OS at a cost of an ulp on outputs, which is the user's call under the
  output-moving rule.
