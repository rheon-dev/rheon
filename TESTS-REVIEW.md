# Second reading, branch t, batch BN (sgt.rs and sgt/), `git diff b06727fc1 48e8e9d49`

Lines are 48e8e9d49's. Nothing was compiled or run in Rust; arithmetic checked in Python where marked (py). A new test
must be seen to pass on the code and fail on the mutant.

## 1. Production code
- Module declarations only, each `#[cfg(test)] mod ...;`. Nothing moves.
- sgt.rs and sgt/ are the same on wave-2026-12-23-4 as at the branch's base, so the tests are not stale there; the
  wave has no `rheon-core-sgt.toml`. **must**, on merging: leave out BRIEF.md, caught-bn.txt, survivors-bn.txt, and
  recount docs/TESTING.md (1571 is the branch's own count).

## 2. Expected values from the code under test
- None that decides a test. stats_tests.rs:482-509 (`a_p_value_at_the_level_is_no_change`) repeats the code's expressions
  to get a tie to the bit, which is the only way to one, and says so. The two p values are in the order it claims (py: .0138
  under .0831; .2206 over .0143).

## 3. Tests that pin a wrong behaviour
- **must** stats_tests.rs:216-219 (`a_step_is_the_regularized_newton_step_of_the_means`): it asserts a step of
  `-1.5 / f64::MIN_POSITIVE` = -6.7e307 (py) at a Hessian and a `lambda_value` of 0, under a comment that says "No curvature at
  all ...: no step". That step is the library fault below, not a behaviour to hold. Drop the assertion on 6.7e307 and
  the line "With none, ...", keep the one at g = 1e10 (no step), and cite the fault as PLAN 1076 beside it.
  If a mutant of `+ f64::MIN_POSITIVE` then survives, it waits for the fault.

## 4. Fragile
- optional observer_tests.rs:202, :343 and stats_tests.rs:110: `log2().floor().exp2()` compared to the bit. It needs the platform's
  `log2` and `exp2` exact at powers of two, which no standard promises for Windows. Use `2f64.powi(-511)` at :110,
  double or halve from 1.0 at :202, and take `2f64.powi(e as i32)` at :343.
- Nothing slow or timed.

## List entries
- Both hold (`GradHessStats::take` and `GradStats::take`, `w > 0.0` to `>=`): at 0 and -0 the square is 0, below
  `MIN_POSITIVE`; a negative or NaN weight fails either form. The line has one `>` that the mutation can match beside `>=`,
  so no column is needed.

## 5. Weak
- **must** tree_tests.rs:192 `a_split_passes_both_tests_at_delta_over_the_cuts`: only one of the two ever binds. In all four
  cases the test of one law has the larger p (py: .00948 over .00873, 1.69e-8 over 1.18e-8, .0134 over .0122, 1.38e-7 over
  9.5e-8), so a tree that skipped the first test (`lowers(&sides, v0, ...)`'s p) would pass this test (whether sgt/tests.rs catches it was not checked). Add a stream whose smaller
  side is the noisier (48 rows, every sixth at x = .5 with y = 1.6 + 2 sin(1.3 i), the rest at 1.5 with y = .1 sin(1.3 i):
  p .0155 for the first, 3.0e-9 for the other (py)), assert first that the first test's p is the larger,
  then split at `2 p (1 + 1e-6)` and not at `2 p (1 - 1e-6)`; `split_of` must return both p values.
- optional tree_tests.rs:654-660 (`an_adaptive_tree_freezes_and_splits_its_exact_values`): the comment gives the children's
  widths, the assertions only `> 0` and `<= 1`; `side` is used only in a message. By the definition the width of the split
  feature is .25 x half the spread of the quantiles of four equal values, 0.3413447460685429 (py, from four bins of ten
  rows): assert it with `near`, first checking that the frozen bins are one a value.
- optional observer_tests.rs:261 "Two of equal distance: the first pair joins": the indices are -2, -1 and 1, distances 1
  and 2, so no tie. Values -1.0, 0.0 and 1.7e308 give -1, 0, 1 (py), a true tie; expect [(-1, 2 rows), (1, 1 row)].

## 6. Names and comments
4, all optional: tree_tests.rs:307 "on one cut's worth of one degree of freedom" (one test, not divided by cuts);
tree_tests.rs:232 (the sentence does not parse); classifier/wrapper_tests.rs:64 `structure` holds the whole `state_bytes()`;
stats_tests.rs:216-217, two comments that contradict each other.

## Recomputed (all agree)
2^-511 squared is the least normal double; 1.5/MIN_POSITIVE; 1e10/MIN_POSITIVE infinite; Kish 1.198 of the two constants and 1 of weights
1 and 1e-20; four p values of `differs`; indices -2, 1 and -1 at 2^1023; 1.6e308 from halves; the grid widths 2, 2 and 4;
freeze widths .5, .25, 1.5, 1.5625; floors 2^9 and 2^10; the tied cuts at -.25; thresholds .625 and 3.4134; cuts .75 and
6.25; bytes 298, 202, 292 and 808; the eight p values and four gammas of the splits; the step's p .0578; weights 6 and 0.

## Library faults met
- **`sgt_classifier` with `lambda_value = 0` (accepted): a leaf that saturates never moves again.** Derived by hand, not
  run. Two classes, rows all of class 1: each attempt steps by about 1/p, and after 36 attempts the score is 37.2, p is 1.0
  to the bit and the Hessian p(1 - p) is 0 (py). Then feed class 0 for ever: the gradient is 1, `delta_pred` returns -1 / MIN_POSITIVE
  = -4.5e307, its square overflows in `slope_scatter` (infinity x 0 is NaN on rows alike, else the variance is
  infinite), so `slope_f` gives None or F = 0 and the step is refused; a cut's loss change is NaN too. The model goes on
  saying class 1 with probability 1. `init_pred = 40` starts there at once. At the default 0.1 the step is -10 and it
  recovers. **Not in PLAN.md** of wave-2026-12-23-4 (934 is about leaf values that wait for a tested step, another matter).

## Not read, not done
All of the range was read, the tests of sgt.rs from line 1000 among them, though 214 of the 783 listed mutants, all from
line 1000 on, were handed to another session. caught-bn.txt was compared with the first list, not re-run. The last commit
does not say that `quick.sh --extended`, fmt and clippy passed.
