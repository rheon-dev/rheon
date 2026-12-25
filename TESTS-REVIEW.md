**From the coordinator.** Tests, lists and test-only counters are yours; library behaviour is not. Do every "must"; brace the counters
named (they compile only for tests, and an unbraced one makes `tests/libm_audit.rs` skip the code after it). The inputs below were
derived by hand: where the crate differs, trust the crate and say so in the commit. Then delete this file and commit with
"Done: BA review" in the message. Your next batch follows on this branch.

# Second reading, branch t (hoeffding_tree_regressor/qo.rs), `git diff 41aab5412 ad34ff150 -- crates scripts`

Lines are ad34ff150's. Nothing was compiled or run in Rust: each counterexample is derived by hand from the
source, its float arithmetic checked in Python where marked (py). A new test must be seen to pass on the code
and fail on the mutant before an entry goes.

## 1. Production code
- Three test-only counters and shortened comments. Behaviour cannot move in a build without cfg(test).
- **must** qo.rs:415-416 (`switches::RESCALES`), :550-551 (`SLOW_INDEX`), :750-751 (`SEARCHES`): `#[cfg(test)]`
  on a statement without braces, so tests/libm_audit.rs skips the next braced block: the `if !(max_w ...)`
  body, `slot_index_large`'s if/else, and all of `update_adaptive`. Write each as `#[cfg(test)] { ...; }`, the
  braces on lines of their own.
- optional: put back the comments shortened there: at :416 "Extreme weight magnitude overflowed the sum;
  rescale by `1 / max_w`, leaving every weighted quantile mathematically identical"; at :551 move
  "`i64::MAX as f64` rounds up to 2^63" from the counter's line to `MAX_F`.

## 2. Expected values from the code under test
None that decides a test; see 5.

## 3. Tests that pin a wrong behaviour
None. Two notes on the crate, neither pinned by a test, both minor:
- `slot_index(x, r)` is documented as `floor(x / radius)`, but a negative x whose quotient underflows gives
  -0.0 and so 0, not -1 (py: -5e-324 / 2).
- the halving walks in `freeze_if_provisional` and `child_radius_from_slice` can narrow the radius 128-fold
  without ever parting the two ends (the second example below).

## 4. Fragile
None found.

## List entries that are false
Equivalent:
- **must** six `QoObserver::promote_exact_to_dyadic` entries, those that start the radius at `r_floor`:
  `if g > 0.0 && g < min_gap {` col 18 `>` to `==` and `>` to `<`, col 29 `<` to `==` and `<` to `>`;
  `let mut r = if min_gap.is_finite() && min_gap > 0.0 {` col 55 `>` to `==` and `>` to `<`. "The same, to the
  bit" fails where x/r underflows. Input: `fed_adaptive(&[-5e-324, 2.0, 4.0, 6.0, 8.0], 4)`: the code starts
  at radius 2 with indices 0,1,2,3,4 and ends at radius 4 with [0,1,2], weights 2,2,1; from the floor the
  first index is -1 and stays -1 under `>>= 1`, ending at radius 4 with [-1,0,1,2] (py). Remove the six; add a
  test of radius 4, indices [0,1,2] and weights [2,2,1]. This pins the underflow noted under 3: if that is
  fixed instead, so that x just below 0 gives -1, the six entries become true.
- **must** (reason only) `freeze_if_provisional`, `target.is_finite() && target > 0.0`, `>=` col 45: "never 0" is
  false: a scale of one subnormal unit times c <= 0.5 rounds to 0. A release build then coarsens nothing, the
  same result, but a debug or test build panics on `pow2_nearest`'s `debug_assert!(v > 0.0)`. Say that, or test it.
- optional: `weighted_quantile_scale`, `if !(total_w > 0.0 && total_w.is_finite())`, `&&` to `||` col 28: the case
  its reason describes cannot reach this arm, which runs only after the sum overflowed. The reason that
  carries: the rescaled sum is about 1 or more and at most the number of slots, so both conditions always hold.

Tolerated ("rounding"):
- **must** nine `freeze_if_provisional` entries: on `while r > r_floor ...` `==` and `<`; on
  `let half = r * 0.5` `+` and `/`; on `if !(half >= r_floor && half < r)` delete `!`, `&&` to `||`, `>=` to `<`,
  `<` to `==`, `<` to `>`. And **must** `child_radius_from_slice`, the same `if`, `&&` to `||`. The two sides
  differ by a factor of 128, or of 2, not in last bits. Input: exact points 1 - 2^-53 and 1, weight 1 each,
  max_slots 6: the scale is 2^-54, the start (8/6)*2^-54, the floor 2^-61; both ends share an index at every
  radius (py), so the code halves seven times to (8/6)*2^-61. The mutants stop at (8/6)*2^-54, and `||` goes
  one further to (8/6)*2^-62. Remove the ten; add one test with two assertions: after
  `freeze_if_provisional(6)` the radius is `(8.0/6.0) * two(-61)`, and `child_radius_from_slice` of the same
  two slots at 6 gives the same.
- The two sign-of-zero entries (`var`, `reliability_var`) and the two `loop` entries hold.
- Every other added entry was read, and no input was found that breaks it.

## 5. Weak
- optional qo_mutant_tests.rs:496 `pow2_floor(a.radius) <= a.radius` is always true; assert `a.radius == 1.0`
  (the scale, about 1.365, is capped at the gap of 1).
- optional `freezing_a_grid...` and `a_child_takes...` compute their expectation with the crate's own
  `slots_x_scale` and `pow2_nearest`, which are tested on their own; literals would be stronger.

## 6. Names and comments: 1
- optional qo_mutant_tests.rs:532-539: the comment speaks of halving, but at max_slots 4 the radius is 100 and
  nothing is halved (`a_childs_radius_parts_its_ends_or_is_none` covers the halving).

## Recomputed by hand, all agreeing
safe_radius_floor at four inputs; abs_diff_finite of +-m and +-0.75m; Kish 3, 2, 4; quantile scale ends 0.1346
and 6.4615; two-value scale 0.5; +-MAX scales m and m(1-t); guard passes 189, 4096, 0, 1, 949; square-root
bounds 0.0302 and 9.1e-4; 78125*2^-33; adaptive slots at radius 2; far radius 2^9, index 2^61, weight 8;
widest-radius merges m/2 and -h/2; frozen radii 8, 1, m/2; child radii 100, 0, 0; bytes 98 and 107;
threshold 0.75m.

## Not read
Nothing in the range. The callers of qo.rs in the rest of the tree were not read.
