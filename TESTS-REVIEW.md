# REVIEW-k: krls and arf, `c632533d5..9eee27acd`

Line numbers are at 9eee27acd. `core/` is `crates/rheon-core/src/`. `eq` is `scripts/mutants_equivalent.toml`, `tol` is `scripts/mutants_tolerated.toml`.
Nothing was built. Claims marked (port) come from Python ports of the code in `k/`, not from the crate, so confirm each with the test named before relying on it.

## 1. Production code changed
None that moves behaviour: only `#[cfg(test)]` counters (`EXACT_SCANS`, `COPIED_READS`, `TRIMMED_STEPS`, `ATOMS_ONE_BY_ONE`) and `mod ab_tests` lines.

## 3. Faults in the crate

**A. must. core/krls/scale.rs:180 `MiniDigest::compress`, and the same merge at :300 `pairwise_diff_iqr`: the 13-centroid bound fails for legal weights (port).**
- Cause: once the running weight of the sorted centroids rounds above `w_sum`, the cumulative share is over 1. Every later centroid too light to move the sum then stays on its own.
- Repro: automatic scale, one feature, rows (x, w) = (2, .3), (1, .2), (0, .1), then weight 1e-20 at x = 3, 4, 5, ... A closed block holds 16 centroids at row 128 and 57 by row 5,000. With the light weight at 1e-3 the count stays at 9 or below.
- Effect: `has_shape` (:389, :493) allows 14 in a closed block, so the crate refuses its own saved state (CLAUDE.md rule 5(a)). The state also grows with the stream, against the module doc's "strictly `O(k)`" (:21) and the byte bound at :517.
- Change: where `s_a >= COS_B` (`q_lim` is 1, :198 and :320) merge without the share test, or clamp the share to 1. Test: the repro, asserting every closed block has at most 13 centroids and that the state saved at row 128 restores.

**B. must. core/krls/scale.rs:736-738: the small-B shrinkage does nothing.**
- `v_shrunk` is a weighted mean of `v_jack` and `v_ar1`, so it never exceeds the larger. `v_jack.max(v_ar1).max(v_shrunk)` is always `v_jack.max(v_ar1)` (up to rounding). The comment says the term stops lucky small-B dips triggering early; the plain maximum does that.
- Change: file a PLAN task to remove `v_shrunk` and its comment, or to use the form that was intended. In core/krls/scale_ab_tests.rs:619 the doc of `rmse_of` repeats the claim: say the variance is the larger of the two. If the term goes, drop the three `eq` entries on it (eq:6195, 6203, 6211).

## List entries that are false

**C. must. eq:6026 (`const CAP`, `+` to `*`) and eq:6049 (`write + 1 >= CAP`, `+` to `*`).**
- "the capacity is never reached: the `k_1` merge holds at most `delta + 1` centroids" is false, by A.
- Input (port): `pairwise_diff_iqr` with sorted = [(0, .1), (1, .2), (2, .3)] then 22 centroids of weight 1e-20 at x = 3..=24, `w_sum` = .3 + .2 + .1 (0.6, where the sorted order sums to 0.6000000000000001), lo 0, hi 24. The cap test fires 8 times.
- `write * 1 >= CAP` then writes one past the array and panics. `13 * 4` keeps 25 centroids, not 17. The IQR is 2.0 both ways here, but moved by up to 13% on 87 of the 300 random streams tried that reach the cap.
- Change: fix A first. If the fix makes the bound true, keep both entries and give the fix as the reason. If A is not fixed, drop both and add the input above as a test (IQR 2.0, no panic), with a second input whose IQR differs for the `const CAP` mutant.

**D. must. eq:6219 (`try_freeze`, `if !(qiqr > 0.0 && ...)`, `&&` to `||`).**
- "a logarithm that is not finite, so the error it leads to is not finite" is false below 0. The log is NaN, and `f64::max` drops a NaN, so the horizon growth reads 0 and the scales freeze.
- `qiqr` can be negative by rounding, since `a + (c - a)` can exceed `c`.
- Input (port of the whole `try_freeze`): `ScaleWarmup::new(1)`, 8 blocks of 2 rows. With a = -0.4826802878750164 and c = 0.6714114753695926, rows (x, w) = (a, 1), (c, 2), (c, 2), (c, 3), then weight 2 at x = -.9, .3, -.2, .8, .1, -.6, .5, -.4, .9, -.1, .4, -.8. The first quarter's distance is -1.1e-16. Today refuses; the mutant freezes with error 0.298.
- Change: drop the entry and add a test that `try_freeze(5.0)` is `None` on these rows.
- eq:6226 (`>` to `>=`, same line) stays, but its shared reason is wrong for the same cause. Write: "at a distance of exactly 0 the logarithm is -inf, the growth infinite and the error infinite, so nothing freezes".

**E. must. tol:1550 and tol:1559 (`ArfClfTree::try_split`, `>` to `>=` against `eps`), kind "tie".**
- The reason calls both sides continuous statistics, but `delta` is a setting, so the bound can be put on the merit. In core/arf/classifier/mutant_tests.rs `strict` with `APART` has merit 1 at n = 16, and eps is exactly 1 where `log(1/delta)` is 32.
- Change: drop both and test them. Find `delta` in the test by stepping doubles near 1.2664165549e-14 until `(libm::log(1.0 / delta) / 32.0).sqrt() == 1.0` (Python's log finds many). With `tau: 0.0`: `merit_preprune: true` on `[APART]` for tol:1559; `merit_preprune: false` on `[APART, ALIKE]` for tol:1550 (`ALIKE`'s merit is exactly 0). No split at that delta, a split at 1.3e-14. Worked by hand, not run.

**F. must. tol:1583 (`ArfRegTree::try_split`, `second_m / best_m < 1.0 - eps`, `<` to `<=`, col 49), kind "tie".**
- Same objection. Stepping `delta` double by double reached `1 - eps == ratio` for 295 of 300 random ratios (port of the formula only).
- Change: test it with `tau: 0.0`: read the ratio of the two merits of a fixed tree, search `delta` near `exp(-2 n (1 - ratio)^2)` in the test, and assert no split there and a split at a slightly larger `delta`.

## Optional

- core/arf/classifier/mutant_tests.rs:1439 `a_class_whose_least_value_is_the_threshold_is_shared` (kind 2): the expected share calls the crate's own `cdf_w2`. Use the Gaussian value: mean 4.5, variance 4.5, so `below` is 2 * 0.2397500611 = 0.4795001222, within 1e-6 or whatever the crate's normal cdf is documented to hold.
- core/krls/ab_tests.rs:1097 `the_ridge_is_resized_where_it_is_due` (kind 2): the oracle calls the crate's `own_size::resize_due`. Write the inequality out in the test: `delta.sqrt() * (m - s).abs() / m > 1e-3 * rows.sqrt()`.
- core/krls/scale_ab_tests.rs:275 `the_pairwise_iqr_of_coinciding_centroids_is_read_from_the_span` (kind 5): it pins quartiles of -1.96 and 0 for a difference that is symmetric about 0. Say in the doc that this is an artefact of how tied pairs are interpolated, or assert only that the IQR is positive and within the span.
- eq:6390 (`WindowState::solve`, `denom > 0.0`): "a squared norm" is not what the code computes; it sums `v1`. The entry was not broken: `denom` was never 0 or below in 400,000 random small linear-kernel windows (port). Give that as the reason.
- eq:6108 (`try_freeze`, span `>=`): the reason says "the same centre". For a feature holding both 0.0 and -0.0 the centre's sign of zero may differ. Add that.
- tol:1696 and tol:1704 (`pairwise_diff_iqr`): state the range of weights the measured 2.6e-14 covers. It does not cover weights spanning many decades.

## Checked and right

- Every other added entry was read, and no input was found that breaks it.
- Over 25 numeric expectations were recomputed by hand or in Python, all right:
  - Forest regressor: weights 5/4/3 of 12; medians 2, 2.5, 3, 5; forest values 4.5, 5, 2, 10/3; charges 32/8/12; alarm shares 36/42 and 6/36.
  - Detector: bytes 1,040 and 1,976; levels 1,276 and 2,556.
  - KRLS: weights 6/8, 1.5/4, 1.5/8 + 1, 3; learned weights 1, 2.5, 1.25, 0.625; clock windows 7/6/4; gaps 2^-1013 and 2^-996; downdate 4; diagonal 5; dropped-row products 4, 0.5, 16.625.
  - Scale: Kish 3.1003, Gaussian variance 1.3604, `C_Q90 / 4`, 0.01, drift ratios 100, 5 and 1/v, coinciding IQR 1.9598.
- Kind 4: no fragile or slow test found by reading. Kind 6: 2 comments (`rmse_of`, the coinciding centroids).

## Not read
- `QoObserver::best_split`; the bodies of `try_spawn_background`, `promote_or_reset`, `sound` and `min_cap_now`.
- core/krls/kernel.rs beyond its diff; the module docs of core/krls/digits.rs.
- Parts of core/arf/classifier.rs and core/arf/regressor.rs away from the entries.
- core/arf/classifier/mutant_tests.rs about lines 290-330, seen only as a diff preview.
