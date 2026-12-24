# Second reading of this branch up to a867902b5

From a reader who had no part in the work. Settle every 'must' line except those under 'Joining with the wave', which the coordinator does at the merge; the optional ones where cheap. Delete this file when done.
**The coordinator's notes.** (1) `dcc`'s fit at the corner is filed as PLAN 1031 and is cured by another session: take `a_fit_runs_to_its_optimum`'s two short cases out until then, and name what they alone caught as held by 1031. (2) The split guard is PLAN 1032, and this session makes that one change to the crate, in a commit of its own: `dw0 > 0.0 && dw2_0 < min_dw2` in `ObsKishGuard::arm`, with the reader's stream as the test, seen to fail first, against a scan on every row and across a save and load; a CHANGELOG entry under Fixed; no layout change. If any existing test or golden digest moves, stop and say so.

Read by git; nothing built or run in Rust. Ports in `m/` (Python: guard, region, region2, adwin, fit, fit2, fit3, fit4, small, values).
A port rounds as the crate does only where it is a plain transcription (guard, adwin, region); fit's objective is written out
for k = 2, so its counts say "the last bits decide", not which way the crate goes on a given machine.

## Production code

Only `#[cfg(test)] mod mutant_tests;` at the end of calibration.rs, calibration/clock_hac.rs, dcc.rs, dcc/fit.rs,
hat/classifier.rs, hat/regressor.rs, hoeffding_tree_regressor/qo.rs. No behaviour can move.

## Product faults

- must: `dcc/fit/mutant_tests.rs:427` `a_fit_runs_to_its_optimum` pins luck as right. On its stream (n 12, seed 25) the first
  step projects onto the corner a = b = 0. There `b` has no information (its row of G is 0), `solve_small` returns None
  (fit.rs, `let Some(d) = solve_small(..) else { break }`) and the fit stops, though f still rises in `a` (gradient 1.05;
  f(0,0) = -9.3990, f(0.2149,0) = -9.2856). It goes on only when `project_into` leaves `a` at a residue such as 1e-16.
  Port: 37 of 400 short streams (n 12 to 80) stop at such a corner below a better point, by up to 1.39 in the likelihood ratio.
  `sound()` is then false (gain infinite), so a start is delayed, not a wrong one taken; which one happens depends on the platform's last bits.
  Fix: `project_into` sets a coordinate held at 0 to exactly 0, and `fit` steps in the parameters that have information
  where a diagonal of G is 0. The same residue makes `feedback = a + δ g > 0` true at 1.3e-18.
- must (small): `ObsKishGuard::arm` (qo.rs:1226) is not "bit-identical to scanning on every row", as its doc says. Where the squared
  weights since the last attempt are lost in rounding (`dw2_0 == 0` with `dw0 > 0`), `n_inc` reads 0 and the guard arms.
  Input: one feature at x = 0, grace_period 2, no bootstrap, weights 1, 1, 400,000 rows of 1e-8, then 6e-3: a scan attempts the
  split on that row, the guard one row later. The guard is `serde(skip)`, so saving and loading just before that row
  moves the attempt: a continuation fault. hoeffding_tree_regressor.rs and arf/regressor.rs use the same guard.
  Fix: `(dw0 > 0.0 && dw2_0 < min_dw2)` in place of `(dw2_0 > 0.0 && dw2_0 < min_dw2)`; the port then agrees with the scan.

## Lists: false entries

- must: `scripts/mutants_equivalent.toml:5986,5993` (regressor `learn_node`, `update_adaptive(..) && f == 0`, `||` and `!=`): "a scan it has
  proved would attempt no split" is false by the fault above. For `!=`: max_slots 2, x = 0 at weights 1, 1 and 400,000 of 1e-8, one row of
  1e-8 at x = 1, then 6e-3 at x = 2 (coarsens): the crate attempts there, the mutant a row later. For `||`: the fault's own
  stream. Both become true once `arm` is fixed; until then delete them or fix first.
- must: `scripts/mutants_equivalent.toml:5923` (classifier `learn_into`) and `:6014` (regressor `learn_row`), `is_multiple_of(gp) && any(capped)`:
  "every change of the cap enforces it" is false. `OnlineModel::set_state_cap` below the least sets `cfg.max_state_bytes`
  and enforces nothing (classifier.rs:1793, regressor.rs:1675). A root leaf, `set_state_cap(Some(1))`, `gp` rows: the crate's leaf
  stays active, the mutant parks it. The bank refuses such a load, so only the core trait reaches it. Add the test, delete both.
- must: `scripts/mutants_equivalent.toml:5830` (rows.rs `advance`, `neg`, `<` -> `<=`): "plus a term that is never -0.0" is false: at b = 0 and a
  negative ∂Q, `b ∂Q` is -0.0. With N̄ = 0 and z = (-0.0, -1) the crate's ∂Q/∂g is -0.0, the mutant's +0.0. Only a zero's sign in the
  state: move it to the tolerated list as `rounding`, beside region.rs's `*v < 0.0`. (`update_targets`' twin in dcc.rs is right.)
- must: `scripts/mutants_tolerated.toml:1634,1643` (classifier, `new_err < old_err`) "tie": an input is easily built. `adwin_delta` 0.6 and the errors
  `0000011111110100011101001001001100000000000000100000000010000001` (or 0.99 and
  `0001000111111111100000000000001000110010000000000001001000001000`) cut on row 64 with the mean 2/7 before and after, to the bit
  (2 of 227,485 changes in the port). A leaf's 0/1 errors are the labels' choice, so a test kills :1634: the crate keeps the counts,
  the mutant restarts them. A branch's error is of the same kind (:1643). Delete both, add the tests.
- must: `scripts/mutants_tolerated.toml:1652,1662` (regressor, the same line): the reason leans on the claim above. Restate it, or test it with the same
  strings on a leaf at mean 0 whose weight (1e300) holds it there (not tried).
- must: `scripts/mutants_tolerated.toml:1597` (fit.rs `fit`, `f > *b` -> `>=`) "tie": built. ADCC on residuals none below 0: N̄ = 0 and δ = 0, so g = 0.01 and
  0.05 give the same f to the bit at all 9 (a, b), and G has no information on g, so the fit returns its grid point: g = 0.01 in the
  crate, 0.05 in the mutant. No start comes of it (G is not definite), but `fit` tells them apart. Delete, add the test on `|z|`.
- must: `scripts/mutants_tolerated.toml:1550,1579` (region.rs `project_into`, `!=` -> `==` and `dist < *b` -> `<=`): "at most 2.2e-16" holds for
  well-conditioned metrics only. One row's information at k = 2 has rank 1, and a row whose share is 1 (a gap that decays all before
  it to 0, or a weight 1e16 times the rest) makes it the metric. In that setting 1 of 3,789 projections moved by 0.72 ((0.178, 0) against
  (0.277, 0.723)). Keep them as ties if wished, but state this: which of two points equal in the metric is kept, any distance apart.
- must: `scripts/mutants_tolerated.toml`, the two `-tol` / `cap + tol` entries above :1579: the size scales with the metric's conditioning.
  2.4e-10 for `<` at a near-singular one; 1.0 at rank 1 (x = (-1e-12, 0.9999), h = [[0.29087434124130573, 0.007667906642287451],
  [0.007667906642287451, 0.00020213811924393472]]). No projection from a real row did it. For `>` none found above 2.2e-12.
- optional: `:1672` (regressor `p_value`, `&&` -> `||`) "input-bound" is stronger than said: `TargetVar::s` saturates at `f64::MAX` and n >= 2, so the
  standard error never overflows, and at 0 both forms decide alike. It is equivalent.
- optional: `:1625` (`1e-12 * (1.0 + f.abs())`): 3.7e-5 in a parameter in 1,820 fits of mine, not 6.7e-6; the likelihood moved by 9e-12 there.
- Every other new entry read and found right, most by proof. Counts (645; 163 in 158) are right here; `columns` right, none missing.

## Values, fragile, weak

- must, fragile: `dcc/fit/mutant_tests.rs:429`, cases (12, 25, 3) and (12, 25, 2): with the normals moved by at most 2 ulps, 94 and 124 of 200
  streams fail `sound()` (gain infinite). The normals come from the platform's `ln` and `cos`. (12, 90, 2) is safe: 0 of 200.
- must, fragile: `dcc/fit/mutant_tests.rs:333`: `(theta[0], theta[2]) == (0.0, 0.0)`: 44 of 100 such streams leave 1e-18 in one of them. Both tests
  want the fault fixed first; a tolerance of 1e-12 does for :333's values, not for its `!feedback`. `libm::log` and `libm::cos` in `normal`
  make the stream the same everywhere, and are worth having in both dcc files.
- `a_fit_stops_at_100_steps` holds (0 of 60 moved), as do the step bound of 100 (at most 69) and `gain != 0.0` (5.7e-12).
- hat and qo: production calls the `libm` crate, so the tests that sit exactly on a bound are the same on every platform.
- optional, weak: `hat/regressor/mutant_tests.rs:1137` asserts `r < c || r >= c`, always true. r = 0.624, 1 - ε = 0.760: assert `<`.
- optional, weak: `calibration/mutant_tests.rs:550` says the rings are cut and moved; it only checks that nothing happens to rings already on the
  elapsed clock. Rename it (clock_hac's own test does the real one).
- Expected values recomputed, 58 checks, all right: `definite`'s two constants (exact rationals and f64); old_form's five Walds, the binomial Wald;
  ring bytes; in qo Kish sizes, reliability variances, merit, combination, radius floor, bucket, four child radii, outlier radius and index,
  12 guard step counts, 3 of its margins; in hat classifier the thresholds, vote averages, Φ(-1) share, marks, the bound at ln(1/δ) = 8, the 0.9/1.0
  gap; in hat regressor the merit ratio, the Welch swaps/prunes/stays (45/45/31), the cut's p value, leaf averages, radii bytes.
  Some ten of the 58 are one-line arithmetic.

## Joining with the wave

- must: hat/classifier/mutant_tests.rs and hat/regressor/mutant_tests.rs are add/add conflicts. The only clashing name is `cfg` in each: here `cfg()`, there
  `cfg(n_features, n_classes)` and `cfg(n_features)`. Append the wave's tests to this batch's files, their `cfg` renamed (say `sized`). Merge the module docs.
- must: in both parents (classifier.rs, regressor.rs) the wave has its `mod mutant_tests;` higher up (after line 1846 / 1717), and git
  merges both lines in without a conflict: drop one, or it does not compile.
- The wave's `the_observer_reserve_is_forty_bytes_a_feature_and_class`, `a_cap_of_one_leaf_is_enough` and `a_cap_of_the_smallest_trees_is_enough` repeat tests here and
  can go. Keep the rest. Helpers to share: the wave's `leaf_of` and this batch's `fed` (classifier) are near the same; not worth merging.
- No test here would fail on the wave's code that does not fail here: all seven production files are the same but for the `mod` line, as are dcc/{mat,region,rows}.rs,
  hat.rs, leaf_linear.rs; what changed in drift, clock and model.rs is not reached by these tests.
- must: `scripts/mutants_equivalent.toml` is gone there. Move the entries to `scripts/mutants_equivalent/`: dcc's into `rheon-core-dcc.toml`, new
  `rheon-core-calibration.toml` and `rheon-core-hat.toml`. None is there already. Conflicts too in `mutants_tolerated.toml` and `docs/TESTING.md`
  (1022, and 321 in 307 there, plus what is left of 44 and 14).
- must: do not bring the batch's root files: `BRIEF.md`, `strip_tests.py`, `caught-*.txt`, `survivors-*.txt`.
- must: clippy (`-D warnings`), by its rules as I know them, not run: `hat/regressor/mutant_tests.rs:1365` `[(&str, fn(&mut HatRegressor)); 6]` scores 257
  against type_complexity's 250. Use an alias, as the file does at line 9 for the other shape.
- libm audit: every new src test file is called `mutant_tests.rs`, which ends in `_tests.rs`. None to rename.

## Not done

No Rust run. The regressor's ADWIN tie and the classifier branch's (:1643) not carried through the tree. The guard's fault is shown on its port, not in the crate.
