# Second reading of batch AL (9e58e08e9)

From a reader who had no part in the work. Settle every 'must' line; the optional ones where cheap. Delete this file when done.
**The coordinator's note:** F1, F2 and F3 are filed as PLAN 1028, 1029 and 1030 and are cured by another session: do not change the crate. Until then no test may hold their wrong answers: take `nl:1407` out, and drop `eq:5636` from the list, naming its mutant in the commit message as held by 1029.

`nl` is `crates/rheon-core/src/kalman/nonlinear/mutant_tests.rs`, `ord` is `crates/rheon-core/src/ordinal/mutant_tests.rs`,
`eq` and `tol` are `scripts/mutants_equivalent.toml` and `scripts/mutants_tolerated.toml`, all at 9e58e08e9.

Production code: two `#[cfg(test)] mod mutant_tests;` lines (nonlinear.rs, ordinal.rs), nothing else.

## Product faults (both files' production `nonlinear.rs` is the same on the wave)

- must, F1: `kalman/nonlinear.rs:1481` `iterated_step`, log and logit links: an index past the clip (+-30) by about 1 stops
  the filter for good. The mean is flat there, but the step still uses `dmu/deta = mu`, so every Newton step raises the
  objective and is halved to nothing, while `P` along the row falls to 9.4e-14 as if the row had taught it.
  Port, Poisson, y = 5, index >= 31: delta = -9.1e-11. Port, y = 1e17 from index 0 (the test below): the index
  goes to 181,898.94, where the clipped objective's minimum is at 30.
  Built wheel (385c83fa5, slot 2, read only): a Poisson stream of mean about 5 with one count of 1e14 at row 500 predicts
  9.4e-14 at row 501 and 1.07e13 at rows 600 and 2,999, `ekf` and `ukf` alike. (`ukf_step`, :1395, has the same guard.)
  Fix: hold the index, and the step, to the clipped range the objective has.
- must, F2: `kalman/nonlinear.rs:1807` `size_slots_counting` asks `self.open::<false>(pi)`, false for every nonlinear
  filter, where it needs `level_open(pi)`. Under `standardize` (the default), a target first seen after the features' means
  have moved has its intercept given a variance by the slopes' sizing, so `level_start` never runs and the level starts at 0.
  Built wheel, two Poisson targets, the second of mean 60 first seen at row 300 (half_life 200, q 1e-5, ekf): it predicts
  3.90, 1.03 (row 320), 15.5 (row 400), 61.5 (row 1,000); with `standardize=False` 59.4, 61.2, 54.7, 61.5.
- optional, F3: `iterated_step`'s 100-step cap can end off the mode, though its doc says it is never reached on a well-posed
  row. Tweedie p = 2.5, log, eta 5.8157221663449832, v 0.13140563266753097, y 0.20155, w 25.535, phi 0.24704: delta -2.887
  (objective 291.07), the mode is -7.0951 (201.24). 2 of 200,000 random Tweedie 2.5 rows; none for the other families tried.

## Tests that pin wrong behaviour

- must: `nl:1407` `a_count_past_every_mean_still_moves_the_index_up` asserts only `beta >= 30.0`. The crate gives 181,899 and
  the right value is 30: it passes on F1. Assert `beta` near 30, and that a later ordinary count brings the index back.
  The older `kalman/tests/nonlinear.rs:603` `clipped_eta_linearizes_at_bound_without_freezing` passes because beta moves by
  9e-11: that filter is frozen.

## Lists: false entries

By a C port of `iterated_step` over 2,000,000 random rows, index within +-12. "sd" is the posterior's.
The first six: delete the entry and add the row as a test. Where a row has two modes, the test should assert the crate's own.

- must: `tol:1508` (`fisher`, `+` -> `*`, col 34, "1.1e-15"): another mode. Gaussian log, eta 3.98945, v 1.228e-5,
  y 117.077, w 28.23, phi 0.0226: delta 0.0014 against 0.7697.
- must: `tol:1517` (`/` -> `%`, col 30, "5.8e-16"): Gaussian log, eta -10.0047, v 831.38, y 111.675, w 0.128, phi 0.485:
  0.134 against 14.72.
- must: `tol:1526` (`*` -> `+`, col 47, "5.5e-16"): Tweedie 2.5 log, eta 11.85, v 577, y 1.29987, w 28.9, phi 14:
  -1.4e-7 against -11.58.
- must: `tol:1535` (`*` -> `+`, col 58, "5.5e-9"): the same row, -5.87 against -11.58.
- must: `tol:1607` (`fc <= f - 1e-4 ...`, `-` -> `+`, "no difference"): binomial logit, one mode, y 0,
  eta 3.9227729036866492, v 16.723160015026959, w 0.18921274957660272, phi 0.014452300838079387: the crate -7.29107, the
  mutant -8.7e-10, 26 sd short.
- must: `tol:1615` (`newton > 0.0` -> `>=`, "tie"): the tie is reached by hand. Gaussian log, eta 0, v 1, y 3, w 1, phi 1:
  the curvature is exactly 0; the crate 0.967863551202904, the mutant 0.
- must: `eq:5563` (`while t * step.abs()`, `*` -> `+`, col 21): not equivalent, up to 8.3e-6 of the step (5.6e-6 sd): Poisson,
  eta 5.67031, v 1.0965e-4, y 291, w 5.40387, phi 1.83927. Move it to the tolerated list.
- must: `eq:5636` (`let cc = ...`, `&&` -> `||`): true only because of F2. Delete it with the fix.
- optional: `eq:5571` (col 34, `>` -> `>=`): its own reason says the last bit moves, so tolerated, not equivalent.
- optional: `eq:5499` (`0.0 / (2.0 * v)`, `/` -> `*`): false for v over half the largest double (`p0 = 1e308` validates):
  0 times infinity refuses the row. Say so.

## Lists: right to keep, stated size wrong

- must: `tol:1499` (`floor`, col 49, "1.0e-7 of the step"): up to 3.0e-4 of the step, under 1.7e-5 sd (Gaussian log,
  eta -11.1208, v 0.44017, y 283.892, w 3.81163, phi 0.294997).
- must: `tol:1553` and `tol:1580` (`eta + delta` -> `eta * delta`, cols 61 and 63, "1.2e-15"): under the inverse link with a
  large index, 6e-7 of the step at 1e12, and at eta 1e15, v = eta^2, y = 3/eta, -5.000e14 against -5.858e14. Limit the claim
  to an index's size, or test it.
- must: `tol:1562`, `1571`, `1589`, `1598` (cols 63, 56, 56, 49): up to 8.3e-6 of the step, 5.6e-6 sd, on the Poisson row above.
- must: `tol:1267` (`b_minus_a`, probit, `d*max(|mid|,1) == 1`, "2e-14"): that is mid = 16 alone. 5e-13 at 64, 8e-11 at 1,024,
  2e-7 at 65,536, 9e-5 at 2^20 (the `b - a` side is the one that is off; the quadrature is right to 4e-16).
- must: `tol:1287` (`b_minus_a`, cloglog, `em * h`, "6e-16", "both hold their digits"): at the one pair given. Up to 2.4e-4 at
  mid 28, d 1.09e-12.
- optional: `tol:1277` (gap 0.1, "under 1e-13 of the value"): 2.6e-12 at mid 0.0022, where the value nears 0. State it of A + B.
- optional: `tol:1489` (`ou_factor_portable`, "6 ulps"): not for a half life near 1e308 (3.5e-4 and more). State the range.
- optional: `eq:4887` (`Prior::quad`): on the wave that function is `#[cfg(test)]`, so the entry excuses nothing. Drop it.

Every other added entry was read and judged, and no input was found: 110 equivalent (the rest of nonlinear.rs, fit.rs,
ordinal.rs's 24) and the rest of the tolerated ones. Remeasured and right: density_deriv_diff's four (1.7e-13 at most, and
6e-15 at the cloglog pair), inv_mills_neg past 1e8 (1 ulp), probit_observed_mid's switch (1.3e-12 against "8e-13", close
enough), observed at delta >= 40 and at -8 (9e-14), link.rs's subnormals. Every `columns` names a real operator, and none
is missing.

Not settled: `eq`'s `step_nonlinear` `self.wj[j] > 0.0` -> `<` rests on `sizing()` reading the same before and after the row's
own ageing; a covariance underflowing to 0 in that ageing (short `revert_half_life`, a huge gap, q = 0) may part them. The
"3e-6" of the three `step_row_into` `&&` entries was reasoned through, not measured.

## Gate on the wave

- must: merge conflicts in both lists' files and `docs/TESTING.md`; the wave split the equivalents into
  `scripts/mutants_equivalent/<crate>-<module>.toml` (there is no `rheon-core-ordinal.toml` yet). The counts 616, 159 and 154
  fall with each entry deleted. Probably also in `ordinal.rs` at the `mod` lines. Leave out the branch root's working files
  (BRIEF.md, caught-al.txt, strip_tests.py, survivors-*).
- must: run clippy and fmt; the last commit's message says its closing checks have not run.
- By reading, no test here fails on the wave: every private item they use is there with the same signature, the row's gate
  that changed is not asserted on, and every entry's `line_has` is there as many times.
- libm audit: both new test files are named `mutant_tests.rs`. Fine.

## Values, fragile, weak, names

- Recomputed apart from the crate, all right: nl's 15 start means, 12 + 3 + 1 Ornstein-Uhlenbeck factors, the scalar gain;
  ord's 6 exponential-tail cases (3 curvatures each), 4 logit tails, 7 probit end classes, held_one's sum (1) and squares
  (5/4096), the prior's form (1.33869689), the two floors and closing gaps, the second-order shift's 9 cases of 5 numbers,
  the 900 gap cases and the 200 "says nothing" cases.
- Fragile: none found. The tightest measured is `a_cut_the_rows_say_nothing_of_has_no_variance`, 5.9e-11 against 1e-9;
  the gap guard's 4/5 bound is met at 0.80004.
- optional, slow: `ord:238` calls the density 150 million times (381 intervals, 65,537 Simpson points) in an opt-level 0
  build: my estimate is 10 s or more. 8,192 points should do; check it against the 3e-10 tolerance.
- optional, weak: `nl:352` compares two filters with the same scratch, so it does not show what its name says.
  `ord:1472` never asserts that the observed curvature had no factor. `nl:891` never leaves a target unseen under
  `standardize`, and `nl:1583` does but checks only read against row, so F2 passes both.
  `nl:1318`'s bisection assumes one mode, which Gaussian log and Tweedie above 2 do not have.
- Names and comments: 3 (`nl:352`; `nl:995` "at any size of r and d"; `ord:2084` "one part in 2^40", which is 2^-41).

## Not done

Nothing built or run in Rust, clippy included. Mutants were judged by reading and by ports, not run. F1 and F2 were seen on a
wheel of 385c83fa5, whose nonlinear.rs is this commit's but for the test `mod` lines. F1's list of families is Poisson, binomial, Gamma.
