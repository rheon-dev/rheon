**From the coordinator.** Correct what is marked NOT READY and the texts and tests owed under READY; both of your questions are answered in it. The numbers of any exceptions are given here at the merge: write "the Nth". Another session has PLAN 1053 (`HalfSpaces::kkt`, active rows and the multipliers' units) on `vm/fix-967`: leave those alone. Then delete this file and commit with "Done: 1028 review" in the message.

# Review of `refs/vm/fix-904` (d5b707752, base 64341964e): tasks 1027 to 1030, 973, 1016, 1024

Reviewed 2026-12-24. Method: the diff read in full; `RowPosterior::mode` and `bracketed`, the garch projection,
`prox_root` and the Tweedie deviance ported line by line to Python and compared with `mpmath` (60 digits) or exact
rationals; then the branch and its base built once each in a detached worktree, with scratch tests on real filters.

| Task | Verdict | What is owed |
|---|---|---|
| 1027 `garch`'s nearest point | **NOT READY** | the code is right, but it moves the frozen fixture `garch_figarch.rs` and the fixture test fails (F1); EXCEPTION-1027 says nothing moves; one assertion (T7) |
| 1028 the clip | **READY** | additions to EXCEPTION-1028, two tests (T5, T6) |
| 1029 the late level | **READY** | nothing |
| 1030 the mode | **NOT READY** | one small code change (C1), four tests (T1 to T4), one CHANGELOG sentence |
| 973, 1016 glm's prox | **READY** | nothing |
| 1024 Tweedie's deviance | **NOT READY** | a regression: 0.0 where 2.2.0 gave `inf` (C2) |
| the branch as a whole | not mergeable yet | F1; rheon-polars' fixtures not run; the cost a row never measured; `BRIEF.md` and the four `EXCEPTION-*.md` still at the root |

## 1. Is each fix the right answer

**1030, the mode.** The step minimizes `f(δ) = δ²/(2v) + w·d(y, g⁻¹(clamp(η+δ)))/(2φ)`. Against a 60-digit minimizer:

- Links with a clip (Poisson log, binomial logit, Gamma log, Tweedie 1.5 and 2.5 log, Gaussian log and logit), 2,800
  random rows: never off a stationary point, never above its start, never `None`. For the convex families it is the
  global least every time. 2.2.0's loop was off in 407 of the 2,800.
- 200,000 rows at the ends of the doubles (weights 1e-100 to 1e100, `v` from 5e-324 to 1e308): no NaN, no infinite
  result, every loop ends. The worst row took 78,059 evaluations of `f` (the halving runs from a step of 1e308 down
  to the index's rounding, up to 100 times). That is bounded; state it in the per-row cost you still owe.
- 40,000 ordinary rows a family: the result differs from 2.2.0 only on rows that take the bracket, about 1 in 1,000
  for Poisson (43 of 40,000), by at most 1.3e-8 of the index, and on every one of them the new answer is the closer
  (worst 0.34 ulps of the index, 2.2.0 1.5e7 ulps).

No constant is tuned. `ETA_CLIP = 30` is not new (glm shares it, the docs already state it); `√ε` is the bracket's
first width and is doubled until the slope changes sign; `4ε(1+|f|)` is `f`'s rounding.

Two things are wrong.

- **C1 (code).** `bracketed`'s exit `if far == near { return Some((far, mu_far, true)) }` reports `flat = true` on
  links that have no clip. `flat` means "the likelihood is flat on the far side", which is false at the edge of the
  inverse and power links' domain: there the mode is real, closer to 0 than the index can show. Rounding of
  `0.5 * (eta + near) - eta` decides between three outcomes for the same kind of row:
  - `flat = true`: the index goes to the domain's edge and `P` is left as it was. Gamma, inverse link:
    `η = 1.7401468462068295, v = 4.797962253195074, y = 6.661623755296755e18, w = 1.2885899186640082,
    φ = 0.9628659201486977`. On the branch: index 2.220446049250313e-16, `P` 4.797962253195074. On 2.2.0: the same
    index, `P` 0.
  - `None`: the row is dropped. By my port, not run in Rust: `η = 4.260460959210743, v = 0.12953486805609726,
    y = 1.792036180564088e16, w = 1.0389425963271397, φ = 0.41947524907201167`. 2.2.0 stepped to index 8.9e-16.
  - an ordinary result.

  Change: return `flat = true` from that exit only at a clip bound (`eta + far <= lo || eta + far >= hi`; both are
  infinite on a link without a clip). On a link without a clip, when the halving reaches the index's rounding
  (`far == near`) or leaves the domain (the mean at `far` is undefined), return the last point inside with
  `flat = false`: that is the mode to the index's rounding and its curvature is the row's own, which is what 2.2.0
  did there. This restores EXCEPTION-1028's "every other `kalman` (linear, `inverse`, `power`) continues to the
  bit" for that class; today 157 of 30,000 random open-link rows return `flat = true` and 138 return `None` where
  2.2.0 stepped. All are rows with a target 1e16 to 1e20 times the mean or a prior at the domain's edge.

- **Wording.** CHANGELOG and EXCEPTION-1030 say the step "ends at its posterior's mode". It ends at the minimum
  downhill of its start. Where the deviance is not convex in the index the row's posterior can have two minima and
  the nearer is taken: 59 of 2,500 random rows under Tweedie `var_power` 2.5 (log) and Gaussian log and logit, 27
  of 2,000 under Tweedie `var_power` 3. Example, Tweedie 3 log: `η = 15.656, v = 0.576, y = 0.01717, w = 54.13`
  ends at `δ = −4.9e-6` (`f = −8.6e-6`); the global least is at `δ = −19.71` (`f = −1238.8`). 2.2.0 did the same,
  so this is no regression. Say "a minimum of the row's objective, the one downhill of the prior", and add a PLAN
  task for the families whose row posterior has two.

**1028, the clip.** Right. The model's mean is `g⁻¹(clamp(η))`, so the likelihood is flat past ±30 and the objective
has a kink at the bound. Holding a step to the bound, searching a prior past it from the bound inward, and staying
where the inside does not beat the flat side are each the least of that objective (checked as above). Leaving `P`
as it was when the least is on the flat side is the Laplace curvature on the side that holds the posterior's mass:
there `f'' = 1/v` exactly, and the inside falls away within 1e-13 of the bound. It is also the safe side. Measured
on the real filter, Poisson, prior index 1.6, `P` 0.01: a target of 1.06e13 leaves `P` at 9.4e-14, one of 1.08e13
leaves it at 0.01. That jump at `e³⁰` is the clip's, not the fix's.

The unscented step's fallback (index before or after past the clip) and the open level (`|g(μ₀)| > 30`) are
consistent with it. Checked on real filters: a first Poisson target of 1e14, 2e14, 3e14 leaves the level open on
those rows and starts it at the first target inside the clip, with `standardize` on and off; 2.2.0 served
10686474581524.46 from row 1 on, for good.

**1029, the late level.** Right, and the smallest change that does it: the slopes are sized while the level stays
open, so `level_start` still runs. EXCEPTION-1029's "one target alone did not meet the fault" holds: a single
target whose first three observations give no start (Gaussian log with `y ≤ 0`) gives the same bits on the base
and the branch under `standardize`, and starts at the first usable observation.

**1027, the projection.** The code is right; the branch is not finished (F1 below). A 3-parameter port against exact rational KKT solves, 15,000 points at three
scales of `ω` (1, 1e8, 1e-8): 205 were sent to the exact solve and none of the accepted points was off the nearest,
in the metric or in the plain projection. A check of both signs and of feasibility would send 469 and find the
same zero misses, so the cheaper check loses nothing. Two notes, neither blocking: the doc says the conditions are
"met with equality" where the code tests one side (`slack <= tol`) and leaves feasibility to the cleanup, so say
that; and `1e-12 * reach.max(top)` compares a step with a multiplier, which is harmless in these runs.

- **F1 (fixture and text).** `cargo test -p rheon-core --test state_fixtures` on d5b707752: 89 pass, and
  `the_committed_fixtures_are_what_this_build_writes` fails on `garch_figarch.rs` ("the text this build writes is
  another"). Regenerated in a scratch tree, the file differs in the saved `theta` of two states, and in nothing else:

  | | committed | this build |
  |---|---|---|
  | first state, `theta[0]` | 0.032652316418177584 | 0.03265231436931037 |
  | first state, `theta[1]`, `theta[3]` | 0.49999988382306626 | 0.4999999151970684 |
  | first state, `theta[2]` | 6.16e-20 | 7.51e-26 |
  | second state, `theta[0]` | 0.12697024403766471 | 0.12697024333494977 |
  | second state, `theta[1]`, `theta[3]` | 0.4999999972327572 | 0.4999999999999999 |
  | second state, `theta[2]` | 1.03e-24 | 0 |

  That is the fault itself being cured (the old sweeps stopped 3e-8 short of the face; the new point is on it, to 2
  ulps), and it moves a parameter by 6.3e-8 of its value. So "What moves on ordinary streams. Nothing measured" and
  "Fixtures. None was regenerated" are both untrue for `figarch`. Change: regenerate that one file
  (`PRINT_STATE_FIXTURES=1 cargo test -p rheon-core --test state_fixtures`, then the run without it), run
  rheon-polars' `state_fixtures` too, and rewrite EXCEPTION-1027 with these numbers and with what the fixture's
  outputs do after the move. The other 89 checks pass, so every frozen state, `figarch`'s included, still loads and
  continues to the bit from where it was saved, and no `kalman` fixture moves. I did not run the base, for load; its
  history has only tests in `garch` since the fixture was written, so I attribute the move to this branch. Confirm
  it with one run on 64341964e.

**973, 1016.** Right. The four cases of the tasks match `mpmath` (1.0069247201869178, 1.0001052491173312,
1.0091643938587622, 0.033900567987084955). 20,000 random rows: a root wherever one is representable, the bracket
used 500 times and never more than 63 passes of its 64. The scaled Poisson forms, the negative binomial's deviance
identity and `far_below_root` were derived again and agree.

**1024: C2 (code), a regression.** For `1 < p < 2` with `l = ln(y/μ) > 709.78` and `(2 − p)·l > 709.78` both
`exp_m1` overflow, `bend` is `inf − inf = NaN`, `bend > 0.0` is false and the function returns **0.0**: a perfect
fit for the worst one there is. Confirmed in Rust on the branch, platform and `libm` alike:
`tweedie(1.2).unit_deviance(1e300, 1e-300)` is 0.0, as is power 1.4; the base gives `inf`; the exact value is 1e361.
The true value can also be finite there: `p = 1 + 1e-12, y = 1e300, μ = 1e-10` is 1.4256028e303.

Change: never return 0.0 for a NaN `bend`. In that case (`bend.is_nan()`, which needs `p < 2`) use

    ln bend = l + ln(−exp_m1(−(p − 1)·l) − (p − 1)) − ln((p − 1)·(2 − p))

and return `exp(LN_2 + (2 − p)·ln μ + ln bend)`, which overflows to `inf` where the value does. Against exact
arithmetic this is within 1.2e-13 at `(1+1e-12, 1e300, 1e-10)` → 1.425602757180919e303, `(1+1e-9, 1e290, 1e-30)` →
1.4716540197317844e293 and `(1.02, 1e300, 1e-300)` → 9.99999999999104e307. Tests: those three as values, and
`(1.2, 1e300, 1e-300)` and `(1.4, 1e300, 1e-300)` equal to `f64::INFINITY`, each for `StdMath` and `LibmMath`.
Keep the final `else { 0.0 }` only for `bend == 0` (the mean itself). Optional, not blocking: for `|l|` near 1e-11
the log form is about 4e-5 relative off; the series `bend ≈ l²/2 · (1 + (3 − p)·l/3)` is exact there.

## 2. Is any ordinary stream made worse; lasting harm from one gross value

Ordinary streams: no (section 1's 40,000 rows a family). Weight 0 does not reach the step. Long gaps and
`label_clock` were reasoned only: every change is inside the row's step and none touches a clock.

One gross value, real filters, intercept and one feature, medians of 10 streams, one target of 1e14 or 1e12 at row
500 of a Poisson stream of mean 5 (prediction at +2, +10, +50, +100, +200, +500, +1,000, +2,500 rows):

| | +2 | +10 | +50 | +100 | +200 | +500 | +1,000 | +2,500 |
|---|---|---|---|---|---|---|---|---|
| 2.2.0, any `q`, either value, both filters | 1.07e13 | 1.07e13 | 1.07e13 | 1.07e13 | 1.07e13 | 1.07e13 | 1.07e13 | 1.07e13 |
| `ekf`, `q = 1e-5`, 1e14 | 3.2e5 | 1.6e3 | 139 | 51 | 16 | 5.8 | 4.95 | 4.95 |
| `ukf`, `q = 1e-5`, 1e14 | 4.6e8 | 6.9e5 | 441 | 75 | 18 | 6.2 | 4.96 | 4.94 |
| `ekf`, `q = 1e-5`, 1e12 | 9.6e7 | 3.8e3 | 181 | 62 | 17 | 5.8 | 4.95 | 4.95 |
| `ekf`, `q = 0`, 1e14 | 8.9e5 | 8.3e3 | 2.4e3 | 2.2e3 | 1.4e3 | 787 | 756 | 423 |
| `ekf`, `q = 0`, 1e12 | 1.5e8 | 6.6e11 | 5.1e10 | 5.0e10 | 3.8e10 | 1.9e10 | 1.6e10 | 8.9e9 |
| `ukf`, `q = 0`, 1e14 | 4.0e8 | 2.0e8 | 3.6e9 | 5.7e9 | 1.8e9 | 2.9e9 | 1.3e9 | 2.6e9 |

So EXCEPTION-1028's table and its sentence on 1e12 stand, for a filter with process noise. Without it (`q = 0`) one
gross count still does lasting harm. That is the Poisson likelihood's own answer (a count of 1e12 carries the
information of 1e12, and nothing opens `P` again), not the step's, and it is far better than 2.2.0. Under `ekf` a
count past the clip is now forgotten faster than one inside it, because the flat side leaves `P` alone. Gamma
(log) and Tweedie 2.5 (log) return as slowly as on 2.2.0, to the digit in most columns: their deviance is nearly
flat in a far mean. None of this blocks; EXCEPTION-1028 must say it (section 4).

Follow-ups for PLAN, not for this branch:

- a target's weight (`wj`, its Kish sum) grows on a row that leaves its level open, so `min_weight` can be met by
  rows that taught nothing (rule 8). The base does the same for a Gaussian log target at `y ≤ 0`; the branch adds
  first targets past the clip;
- an open level is withheld under the warm-up's reason; it deserves its own;
- past the clip a row teaches nothing however surprising it is (`y = 3` at `η = −50`). That is the clipped
  mean's meaning; whether the deviance should run on past the bound is a question of definition.

## 3. The author's two questions

**(a) A 2.2.0 state saved after its index ran away. Starting anew is enough: no restart at load, none in the model.**

- Run on the branch (`q = 1e-5`, 2,300 Poisson rows of mean 5, `P` from 1e-12 to 1e-6): from coefficients
  `[2e4, −3e4]`, `[−2e4, 3e4]`, `[1e5, 1e5]`, `[−1e4, −1e4]` no row of 2,300 predicts between 1 and 25, under
  either filter; about 2,290 rows sit at 9.36e-14. From `[35, 0]` and `[60, 40]` the branch is back within about
  100 rows (2,124 to 2,163 rows of 2,300 between 1 and 25), where 2.2.0 never returns from `[35, 0]`.
- That is the model's answer, not a defect of the step. At `η ≈ −7,000` with `y = 5` the whole deviance to be won
  is about 300, and the prior charges `δ²/(2v)` for a `δ` of thousands. Even with no clip at all the return would
  take about 17,000 rows at `q = 1e-5`.
- No condition separates such a state from a sound one. At load there is no row, and a coefficient's size means
  nothing without the feature's scale (`standardize=False` with features in 1e-6 units has sound coefficients of
  1e5). In the model, "the prior is past the clip by many standard deviations" also holds on any row far outside
  the features' range. A rule that fires only on states the old step made is a row count by another name.
- A new stream cannot reach the state: the step is now held to the clip, so the run of 1e4 to 1e5 never starts.
- A reset would give exactly what a fresh model gives, and the user can see the state is lost: nearly every
  prediction is 1.07e13 or 9.4e-14. Say that in the CHANGELOG, with the cure (fit again).

**(b) First observations past every mean the link gives: withholding is right.** The level starts from a flat prior,
and the likelihood is flat past the clip, so their product has no mode and no finite variance: there is nothing to
start from. 1.07e13 was the bound, not an estimate, and 2.2.0 then never left it (run: 10686474581524.46 on every
later row, with targets of 5 to 7). The branch starts the level at the first target inside the clip. It waits on
the condition, not on a count of rows.

## 4. The exception texts

True where I could check them (the 1e14 table's later columns, the 1e12 sentence, the lost states' prediction of
9.4e-14, 1029's single-target sentence, 1027's kind). Not reproduced: "8 of 40", the binomial log-loss figures,
the 36 and 48 garch streams, 1029's table. Changes:

- **EXCEPTION-1028**: give the table's `q` and feature count. Add the `q = 0` rows of section 2 and the sentence
  that a count inside the clip then weighs as its size, by the model. Add that Gamma and Tweedie above 2 return as
  slowly as before. Add how to recognise a lost state. Its "inverse and power continue to the bit" is true only
  after C1.
- **EXCEPTION-1030**: "Poisson ... do not move" holds for its streams, not in general: about 1 Poisson row in 1,000
  at wide priors moves, by at most 5e-9 of the index, toward the mode. Replace "ends at its posterior's mode" as
  in section 1.
- **EXCEPTION-1027**: untrue as it stands (F1). `figarch` moves, by 6.3e-8 of a parameter on the fixture's own
  stream; say so, and say which of its 36 and 48 streams were `figarch` and how they could show nothing.
- **EXCEPTION-1028**: "See the last commit's message for what the fixture tests print" points at a message that
  says the fixtures were not run. My run: no `kalman` fixture moves in rheon-core. State that, and rheon-polars'
  result once run.
- All four become entries 101 to 104 of `docs/records/STATE-CONTINUATION.md`, CLAUDE.md's count follows, and
  `BRIEF.md` and the `EXCEPTION-*.md` leave the root.

**The one question for the owner** (118 words):

> Four fixes change what a model saved by 2.2.0 does when it continues; none changes the file. `kalman` with
> `filter="ekf"` or `"ukf"`: (1) after one gross target it no longer sticks at 1.07e13, but a model already stuck
> when saved stays stuck and must be fitted again; (2) under `standardize`, a second target first seen after the
> save starts at its own level, not near 1; (3) about one row in 1,000 moves, by up to 1e-8. `garch`: (4) a
> parameter at its bound now lands on it, moving one frozen `figarch` state by 6e-8. May saved models continue
> under the corrected steps, as rule 5's exceptions 101 to 104, or should old states keep the old steps?

## 5. Tests: conditions with one side or none in the default tier

All of the branch's default-tier tests pass here (clip 4, mode 1, late level 2, nearest 2, family ends 2, prox ends
7). `every_step_ends_at_a_minimum` and `few_projections_of_a_stream_are_solved_twice` are `#[ignore]`; a mutation
run that does not pass `--include-ignored` sees neither, so each condition below needs a default-tier test.

- **T1** the bracket reached because no step lowers `f` (`!moved && !near`); only the cap's route is tested. Poisson
  log, `η = 3.3823324784909072, v = 0.014209895317881294, y = 26, w = 1, φ = 1`: the mode is
  `δ = −0.03463292509594082` (60 digits); the branch gives −0.03463292509594096 and 2.2.0 −0.034632920700121694.
  Assert to 1e-12 relative.
- **T2** the bracket with the mode above its start (`down = +1`): mirror the Tweedie 2.5 row, the target far above.
- **T3** the bracket on a link not defined at 0: both sides of `eta + far <= 0.0`, and after C1 the two rows of C1
  (a result, `flat = false`, index above 0, `P` below its prior).
- **T4** the bracket's `far == near` exit at a clip bound (`flat = true`, `P` unchanged), and a prior past the clip
  whose inside search needs the bracket.
- **T5** `past && held` in the line search: a mutant there gives the same value unless a row needs a second halving
  after being held to the bound. Pin one, or show the mutant equivalent.
- **T6** 1028 with 1029: a first observation past the clip under `standardize=true` (the present test has it off).
  My run of it passes; it needs to be in the suite.
- **T7** `garch`: assert in a default-tier test how many projections of a small fixed set take the exact solve
  (today the count is printed, and asserted only in the ignored test), so that `complementary` returning always
  true or always false, and its tolerance's arithmetic, are each caught.
- **C2's tests**, above.

Covered on both sides already: the unscented step's two fallback conditions, `level_start`'s bounds, `if !flat`.

## 6. Not checked

- rheon-polars' frozen fixtures, and rheon-core's on the base (F1's attribution rests on the diff and the history).
- The whole suite, `quick.sh --extended`, `fmt`, `clippy`, the docs build. My run of `kalman::`, `garch::nearest`,
  `garch::linalg`, `glm::prox` and `family` was stopped for load after 292 of 364 tests, with no failure.
- The cost a row (owed by the author, with the worst case of section 1).
- "8 of 40", the binomial figures, 1029's table, the garch stream counts.
- `gjr`, Student-t and garch with inputs (the port is the 3-parameter set); `label_clock` and long gaps by a run.
- The `None` row of C1 in Rust (port only).

Pre-existing, seen in passing: the Gamma deviance loses digits where `y/μ` is subnormal, and at weights near
1e100 `grad²` overflows and settles a step early.
