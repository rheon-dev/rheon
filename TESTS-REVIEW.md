# Review b2: 04e23a027 against cb70504f6 (read by git, nothing built)

## Must
- sandwich/guard_tests.rs:300 `a_windowed_test_of_nine_picks_of_one_coefficient_gives_no_statistic`: passes by a rounding, not because the matrix is
  singular. The code's arithmetic by hand (b2r/nine.py): the picked covariance is nine by nine of 0.6666666666666667, and the first eight
  pivots all come out above 0 (0.67, 7e-17, 1e-33, ... 2e-114); only the ninth is negative, -4.8e-130, with fused operations (arm64, x86 with AVX2).
  Without them (x86 without AVX2) all nine are positive, it factorizes, and the test should fail.
  Change: feed one row only, `s.update(&[1.0], 2.0, 1.0, 1.0)`, and drop the `-2.0` row. Bread 1, meat 4, no lag sum: the block is all 4, its root is
  exact, the second pivot is exactly 0 on every CPU, and the answer is `None`. Make the first assertion
  `assert_eq!(s.wald(&[0], true, &[0], &[1.0]), Some(0.25))`. It still notices the `p <= 8 && q <= 8` guard loosened (nine picks overrun the stack form).

## Kind 3: a fault in the crate the test above walks past
- sandwich.rs `wald` (general form and stack form): its doc promises `None` where the picked block does not factorize, but a singular block often
  does factorize, by its rounding, since a pivot need only be above 0. In a Python port of the general form (b2r/nine2.py), 2,000 random values, one coefficient picked
  twice: 49% factorize (three times 24%, four 13%, nine 0.3%). With equal distances the statistic is then right; with distances 1 and 1.1
  it is 1e13 to 1e17. The one caller in the crate I found, the calibration's test, picks two different coefficients, and there a
  rank-one block comes with a distance in its range, which reads about right. So: reachable by a direct caller of `wald`, not shown for a model.
  Change: a PLAN task; `positive_definite`'s relative pivot (`d_j > √ε` of its own diagonal) is the rule the window's meat already has.

## Optional
- sandwich/state_tests.rs:230 `the_quantile_densitys_bytes_bound_what_it_holds`: `at_most` is the constant's own formula again. The
  assertion against the saved bytes is the real one. Say in the comment that `at_most` is the worst case the sketches' band allows, or drop it.
- sandwich/reads_tests.rs `check`: whether the window's meat is definite is asked of the crate's `positive_definite`, so a wrong threshold there would
  move both sides. Its own tests hold it (hac_kernel.rs); name them in the comment.

## Equivalent entries (22 added, none tolerated): all hold
- `bandwidth` (3 entries): ran the guard's four mutants over 9 levels, 11 to 13 counts (0, NaN, infinite, and those putting `τ ± h_n` at 0 or 1) and
  8 scales (0, infinite, NaN, below 0): 3,712 comparisons, no difference (b2r's port in a3/c2.py).
- `add_penalty` (5): `c` is called with a position above 0 and an intercept only; the factorization writes 0 above the diagonal (`rung_entry`) and its
  jitter reads the diagonal, so an infinite entry there (`/` at an origin of 0) is not read either.
- `sandwiches`, `add_lags_both`, `off == 1`: hold as written.
- `wald_windowed_small` pivots: an exact 0 in the bread can only survive at the last pivot (an earlier one makes the next infinite or NaN),
  and there every solved column's last entry is not finite. The three pivots of the tested block: hold, 0/0 included.
- `wald_windowed_small` indices, `wald`'s `reserve` and `sub[b * q + a]`: nothing reads what they write, in the path past order 64 too.

## Kinds 1, 2, 4
- 1: the two counters are `#[cfg(test)]` statements and a `#[cfg(test)]` `thread_local!`: the release build is as it was. The rest are `mod` lines.
- 2: none beyond the two above. `hall_sheather` is used in sums_tests, but is held to statsmodels elsewhere.
- 4: the nine picks. dist_fit's two edits: `5e-9` is the double nearest the true 4.999999999999999875e-9; the other is a closure for its function.
- Recomputed: 1e100² = 1e200 and twice it, to the bit; the overflow and non-overflow sides of the cluster, closed and `hc2` cases (1.44e308, infinite,
  infinite, infinite, 1.74e308); the window's infinite and Bartlett's 1.524e308 meat; Mills' ratio at 10, 40, 1e8, 2e8; the nine pivots. By hand: the
  decayed bread, meat and cluster sums, the cluster meats 1 and 5, the scores at a residual of 0.
- 6: 0.
- Merge: `wave-2026-12-23-4` also appends to the end of sandwich.rs (`SOLVED_ALONE`, `mutant_tests`). Keep both.
