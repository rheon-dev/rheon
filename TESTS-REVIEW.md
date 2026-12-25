# Second reading, branch h, `git diff f28e8781b 6b6feb576` (batch AA, batch h's hmm lines, batch BG on lasso)

Lines are 6b6feb576's. Nothing was compiled or run in Rust: counterexamples are derived by hand from the source,
their float arithmetic checked in Python where marked (py). A new test must be seen to pass on the code and fail on
the mutant before an entry goes. Nothing of this range is on wave-2026-12-23-4 yet.

## 1. Production code
- Only `cfg(test)` modules and counters. Behaviour cannot move in a build without cfg(test).
- The brace-less `#[cfg(test)] let mut passes = 0;` in hmm/factor.rs `lift_sigma` hides nothing from
  tests/libm_audit.rs **once on the wave**, whose parser now ends a pending cfg at a `;`. Nothing to change.
- **must**, on merging: leave out the root files BRIEF.md, caught-*.txt, survivors-*.txt, strip_tests.py. The
  branch's lists are single files; the wave has one a module, so move each entry to
  `scripts/mutants_equivalent/rheon-core-<module>.toml`.

## 2. Expected values from the code under test
- optional family.rs:1301 and :1322: the closed forms are the code's own, compared to the bit. Both sides call the
  same math functions, so this is not fragile; say in the comment that the test holds which branch is taken, not the formula.

## 3. Tests that pin a wrong behaviour
None. One that misleads:
- optional expectile/stream_tests.rs:67 `a_row_after_rows_that_teach_nothing_decays_by_the_stamps_span`: it says
  "the steps are capped at 2" and hands raw stamps 0, 5, 10, then asserts a decay over 10. The stream's stamps are places
  on the *decayed* clock (`OnlineModel::stamp_next`), so under a cap of 2 they would carry the time removed and the
  span would be shorter; as written it reads as if `gap_cap` did not bind. The value 1.5 is right for what is
  handed. Change the comment to "The steps disagree with the stamps on purpose: the stamps decide".

## 4. Fragile
None found on the branch itself. For lasso after PLAN 908 see below.

## Lasso against PLAN 908 (c28d8e8f1, on the wave)
- **must** lasso/floor_tests.rs:73 `a_pairwise_window_that_drops_rows_counts_its_failures`: **will fail**. It needs
  failures (over 0 by row 400, 300 more later) from descents that run out of sweeps; with 80 rows over 50 features the
  Gram is definite, the exact step now solves it, and there are about none. Rebuild the stream as the wave's
  `a_cap_hit_past_the_warm_up_is_a_solve_failure` does (after row 200 each feature is the first plus 1e-2 noise, the
  second the first plus a trace under the Gram's rounding, so `face::definite` is false).
- **must** lasso/floor_tests.rs:66 `a_pairwise_window_that_has_dropped_no_row_is_in_its_warm_up` (asserts 0): becomes
  vacuous, for the same reason. Use the same indefinite stream, and assert that a descent did stop short there
  (its fit differs from one at a large `max_iter`).
- **must**: these two hold the mutants of `solve_in`'s pairwise `at_limit` and `*all > 0`; run those again after.
- **must**: `mod mutant_tests;` on the wave sits where h adds its four modules: keep both sides of the conflict.
- Not affected, by reading: `every_descent_is_counted_as_an_attempt`, the read, late and state tests, the ties, the
  sums past the doubles. No lasso entry's `line_has` is gone from the wave's source.
- Left survivor lasso/kish.rs:54:24 `!=` to `==` in `floor_withholds` waits on the library fault PLAN 1075 (on the wave).

## List entries that are false, or whose reason does not carry
- **must** tolerated constraint `project_group`, `r(i) > r(p)`, `>` to `>=` ("at most 4.0e-15"): false far out. Group of
  v = [7e16, 7e16], total 1, lo 0, no upper bound, equal scales: the code gives (1, 0), the mutant (0, 1), the exact answer is (.5, .5)
  (py; a port of the function). Three coordinates: (1, 0, 0) against (0, 0, 1). At 1e10 the two agree. The size
  is the rounding of `v`, up to the whole total. Either add that input as a test of "the first of equally soft takes
  the rest" and drop the entry, or restate: "up to the rounding of `v`; 4.0e-15 at ordinary `v`".
- **must** equivalent exact.rs `round`, `>` to `>=`, no columns: the line has three `>` (columns 10, 54, 72). At column
  10, `n > 0` to `n >= 0` reads `p[n - 1]` at n = 0 and panics. Add `columns = [54, 72]`.
- **must** equivalent `Ftrl::teach`, `*` to `+`, `line_has = "(err.abs() * zw_max,"`: without columns it also covers
  columns 45 and 54 of that line, which are listed as tolerated, not equivalent. Add `columns = [24]`.
- **must** (reason) tolerated `Ftrl::teach`, columns 45 and 54, "differ only for a feature past 1e100": the bound is
  also divided by `alpha`, which need only be above 0. alpha 1e-206, a feature of 1e100, step weight 1000: the code skips
  the row and the mutant learns it; alpha 4.5e-309, z 1, p .5: the reverse. Write "at an `alpha` above about 1e-200,
  only for a feature past 1e100; at a smaller one the row skipped can differ".
- **must** (reason) equivalent `Expansion::canonicalize`, `+` to `*` and to `-` on `[0.0f64; MAX_PARTS + 1]`: true, but the
  argument as given is short: gaps of 53 and 54 in turn would fit 40 (20*53 + 19*54 = 2086 <= 2097). Write:
  "a gap of 53 is an exact tie, which leaves a power of two whose rest lies inside it, so the gaps after it are 54 or more
  until one of 55 or more; 39 gaps take at least 39*54 - 1 = 2105 > 2097 binades, so at most 39 parts".
- **must**, by the brief's rule ("a broken fast path with an exact fallback is not equivalent"): the ftrl entries "only
  which kernel runs" for `>=` to `<` in `Ftrl::teach` (`k - off >= 8`, `k >= 8`), `ftrl_max_abs_n` and
  `step_row_into` (`n_slopes >= 8`) turn the lanes off for every wide row. Drop them; count the lane kernels' calls
  under `cfg(test)` and assert one at 16 slopes and none at 3, as glm/cost_tests.rs does. Those of `-` to `+`
  only move the cut by the intercept and may stay.
- **must** three duplicates, to drop on merging: `CorrChange::begin_monitoring` `>` to `>=` (covered by an entry without
  columns), lasso `step_row_into` `fine` `-` to `+` (columns 47 and 58 held already), lasso `soft_over` `<` to `<=` (on
  the wave). Then recount docs/TESTING.md and the totals in the lists.
- optional (reason) `Ftrl::coefficients` and `coefficient_row_into`, `&&` to `||`: the 0 the mutant adds turns -0.0
  into 0.0. Add "but for the sign of a zero".
- optional (reason) `Ftrl::ensure_buffers`, `&&` to `||`: beside a scaler it allocates on every row. Add "at the cost of an allocation".
- optional (reason) tolerated loops `part_mul`, `part_rows`: they are endless, but with ADD true the entries pile
  up rather than being "written before". Drop that clause.
- The other entries I could not break. `cd_sweep_split`'s loop never ends; `floor_div`'s "delete -" ends in no practical time.

## 5. Weak
- optional family.rs:1272 `the_score_is_the_slope_of_the_deviance`: its comment names the Fisher weight, which it does not test.

## 6. Names and comments
6, all optional: constraint/mutant_tests.rs:95 "1e-6 past" (it tests 1e-8), and its doc on `on_sum`, which says "the larger
of" where the code (and `on_sum`'s own doc, also wrong) adds the two; ftrl/reference_tests.rs:238 "two lanes of
four" (two wide on arm64); the hmm lift "in two passes" (least-normal/2 takes one); lasso/late_tests.rs:2 "weighs it
from the row it was learned on" (the weight handed already holds that decay); the expectile comment above.

## Recomputed (all agree)
class_metrics .75 and .5625; `on_sum`'s bounds; the far coordinate -0.89; the encoded lengths; floor_div .7 x 3 = 3; the 2^53
limit; the negative binomial closed form; Gamma 2(600 ln 10 - 1); Tweedie at p = 30; hmm's far row 1001, its subnormal passes, its
two restart thresholds, lambda W + w; ftrl Kish 6.25 and 3.25, the shares 2^-1050 and 2^-997/1e10, 1.59e308, alpha at
1e200 and 1e-200; window weights 7, 507 and 1 + 1e-10; expectile's nine slide sums, 7/1152, 1/6, 1.5; lasso Kish 8.

## Library faults met
- lasso, windowed row after a gap: PLAN 1075, already filed. No other.

## Not read, not done
Every line of the diff was read. No mutant was run, so whether each test kills its mutant is the branch's word.
