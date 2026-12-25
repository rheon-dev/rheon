# Review of batch CA, refs/hand/d (5ec7b17be) against 2645214e1

Files: `lr` = `isotonic/late_rows_tests.rs`, `lw` = `lasso/late_window_tests.rs`, `ss` = `lasso/solve_schedule_tests.rs`,
`eq` = `scripts/mutants_equivalent/rheon-core-lasso.toml`. Nothing was built or run in Rust; checks are Python copies.

## 1. Production code

Only `#[cfg(test)]` items: the module lines, two thread-locals in `lasso.rs` (`FACE_STEPS`, `WALKED`) and the two pushes to them
(in `solve_in`'s walk and in `descend`). A release build has none of them; no behaviour can move.

## 2. Values from the code under test

None. `lr`'s min-max formula is a definition; `lw` writes the errors out from the rows; the coefficients in `lw` are held to a model
without a window fed the same rows (the library against itself, but by another path: a property, not a copied number).

## 3. Tests that pin wrong behaviour

None.

## The lists

- must: `eq`, last entry (`step_row_into`, guard `select_half_life.is_some()` -> `true`). False as an equivalent. `(p / age) * age` is
  not always `p`, also for `p = fl(w * age)`: where `p` is a power of two the doubles below it are twice as close, and the product
  can fall on the one below. 3,000,000 random weights miss it because `p` must be a power of two. `half_life = 4`, a row 1 clock unit
  late (`age = 2^-0.25 = 0.8408964152537145`) of own weight 1.1892071150027212: `p = 1.0`, and the mutant's weight is
  0.9999999999999999. Also 1 unit late at weight 0.5946035575013606 (0.5, 0.49999999999999994) and 5 units late at 2.3784142300054425.
  It moves `sel_w`, which is saved in the state.
  Change: delete the entry (TESTING.md's 2338 becomes 2337) and add a test. No window, `half_life = 4`, `select_half_life = None`; feed
  rows in order, and before each make two clones, both stepped at `d_clock = 0` and weight 1.0, one after
  `hold_row_age(0.8408964152537145, 1.0)`: `sel_w` is the same to the bit. The first row the selection scores has `sel_w = 0` before
  it, so the weight is stored as it is and the mutant shows. The original never uses the platform's `exp2` here, so the test holds
  on every platform. (Or move the entry to `scripts/mutants_tolerated/` as "rounding", 1 ulp; the test is better.)
- true: `eq`, `l1_ratio > 0.0` -> `>=`. At a ratio of 0 every walked `l2` is `l1 / 0`, infinite, `rho / inf` is 0 of either sign, and
  the first sweep moves nothing and settles. In the solve after it a -0 changes only the sign of a zero `rho`, which `soft_over`
  returns as +0. Tried: held features, `positive`, infinite or NaN entries of `c`, `d = -0`, the split sweep's skip of zeros, and
  the counters (a walked descent is not in `solve_attempts`). None tells them apart.
- The count: the files hold 2338 entries, as TESTING.md says.

## The endless loop, lasso/walk.rs line 28

No input can bound it: the mutants that never end (`&&` -> `||`, either `<` -> `<=`, `0.0 < at` -> `==`, `at < vanishes` -> `>`) push inside `points`, so
a test has nothing to look at before it returns. A check inside can, in one line, before `out.push(at)`:

    #[cfg(test)]
    assert!(out.len() < 34, "a walk of more than 34 points");

34 is the function's own documented bound ("never more than 34"): `at` starts at `f64::EPSILON * vanishes` or more, and
`log3(2^52) = 32.8`, so 33 points, 34 where that product rounds down in the subnormals. The existing tests reach each of these loops
(`vanishes` infinite with an infinite limit, `5e-324` with a limit of 0), so each mutant then fails after 34 pushes, at no memory.
- optional, but worth it: CI's `MUTANTS_MEMORY_MAX` is 12G and the session saw 14 GB, so each such mutant ends as a killed process.

## 4. Fragile

None found. `lw`: `sin` makes only the data, and the choice of penalty is compared exactly, but in a Python copy the least gap between
the best and the second error is 4.0e-3 (half-life 4) and 1.1e-4 (half-life 10), relative, against the 1e-9 the errors are held to.
`ss:18`: a sweep that moves nothing would end the descent early; in a Python copy with random last-bit noise, 300 of 300 runs gave
5 early and 15 late steps, where the test asks for 2 and 5. `ss`'s exact equalities are products of powers of two or the same product.

## 5. Weak

- optional: `lr:97` `late = i % 3 == 0` has the period of `x = i * 7 % 3`, so every late row has x = 0 and first target 0, and only one
  of them (row 6, behind row 3) goes in among younger equal rows, the case the file is about (`younger` in `step_row_into`). Use
  `i % 5 == 0`: late rows then come at all three `x`, and all 58 tie with a younger row on target 0, 15 on target 1; both
  `mended` counts stay over 20 (297 and 294, counted).
- optional: `lw`'s header names "the weight it chooses a penalty with"; no assertion reads a weight, only means, which a common factor
  leaves alone. Say "the mean errors it chooses a penalty by", or assert the window's `n_eff` too.

## 6. Names and comments

1 (the header above).

## Recomputed

- `lr`: all 402 predictions a target has rows for, the min-max formula against scikit-learn's `IsotonicRegression`: difference 0. In
  199 of them neighbours are pooled, so the fit is not only the means. Both `mended` counts (297, 294).
- `ss`: the step schedule (1 to sweep 9, then 2, 4, 8, 12); the walk's three least-penalty cases by hand.
- `lw`: the penalties chosen, 260 a half-life, all three chosen under both.

Not read: `lasso/face.rs`'s and `isotonic/blocks`'s own tests; whether each mutant the commit counts as caught is caught (not run).

## What to do (the coordinator)

Do this first, before going on with batch CM: the must, the `cfg(test)` assertion in `lasso/walk.rs`, and both optional points.
Prove the new test against the `true` mutant by hand, and one of the endless walk mutants against the assertion (it should now fail
in seconds). Then delete this file, push with "Done: CA review" in the message, and go on with CM.
