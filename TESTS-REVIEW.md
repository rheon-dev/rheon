# Branch l, batch BQ (glm): c23fe00ea..e133b9ba5

Read in full: the four new test files, the 14 list entries, the TESTING.md counts. Read by git, nothing built or run in Rust; numbers come
from a Python port of `negative_binomial_root` (`l-bq/port.py`, `sweep.py`, `ext.py`, `pert.py`).
Production code: no line changed; `glm.rs` gains four `#[cfg(test)] mod` lines only (236,603 bytes, under the limit).

## Must
1. **Kind 5, `glm/root_pass_tests.rs`, `solved`, the tolerance** `1e-9 * want.max(1e-6)` is 1e-15 absolute for a small root. The roots of
   `a_tiny_move_is_found_from_the_fisher_step` are 1.6e-16 to 2.2e-12, and in 7 of its 16 cases (all of eta -4; eta 0, 3 and 5 at alpha 50)
   the tolerance is 2.9 to 6.1 times the root: a move of 0 passes. Change to `1e-9 * want`. The port is within 7e-15
   of a 60-digit root in those cases, and within 5e-13 in the three of the other test, so it holds on every platform.
2. **Kind 2, `glm/root_pass_tests.rs`, `by_bisection`** evaluates the solver's own rearranged equation, `m/wq (1/y + alpha om) + exp_m1(m - top)`,
   term by term as the code does. A wrong clearing of the denominator would pass. Bisect the definition instead, still in the move:
   `let e = f64::exp(eta + m); if m * (1.0 + alpha * e) - wq * (y - e) > 0.0 { hi = m } else { lo = m }`, with `eta` a parameter beside
   `top`; and write that equation, `δ = wq (y - μ e^δ)/(1 + α μ e^δ)`, in its doc comment. Checked in doubles: it agrees with the solver to
   6e-12 or better in all 20 cases, so item 1's tolerance stands.
3. **`mutants_tolerated.toml`, the cap entry** (`replace < with <=`, `while passes < PROX_PASSES`): "which no input found reaches: at most 13
   passes" is false. `alpha` may be any finite number above 0. eta 6.793621406800618, y 892.1385153585163, wq 1.1437420107816052e+106,
   alpha 1.782698868870321e+304 stops at pass 64, the mutant at 65; roots 5.698362724859044e-212 and 5.698362713610939e-212. The entry
   stays, with this reason: "one more pass is taken only at the cap of 64, met only at `alpha` near the largest double (from about 1e290),
   where `d / wq` is subnormal; there the two roots part by 2e-9 of a move of 6e-212, far below the rounding of `eta`".
4. **`mutants_tolerated.toml`, the six midpoint entries** (`next = lo + 0.5 * (hi - lo);`): "by at most 5.4e-15 of the root" is false at the same
   extreme. eta -0.3191373412417633, y 0.7267757261708631, wq 2.599233930815279e+181, alpha 3.507487667395616e+307 gives 3.2105e-142 in 53
   passes and 2.7293e-142 in 3 under the mutants (15%). Again no output can show it. Add to each reason: "at `alpha` from about 1e290, where
   `d / wq` is subnormal, by up to 15% of the root in 200,000 draws, a move of 3e-142, far below the rounding of `eta`".

## Optional
- **Kind 4, `root_pass_tests.rs`, the first case's bound of 14 passes.** With each `exp`, `expm1`, `ln`, `ln_1p` moved by -1, 0 or +1 ulp at
  random, 150,000 runs took 5 to 13 passes: it should pass everywhere, by one pass. Set the bound to 20, after checking that the
  mutant it is for (`v >= lo`, 64 passes) still fails. The other two cases took 4 and 3 passes in every run, bounds 5 and 4: sound.
- `row_guard_tests.rs`, `the_negative_binomial_guard_replaces_only_an_upward_step`: `is_some()` leaves the multiplier unread. Its value is the
  root of item 2's equation at `wq = 0.2/(1 - 0.3 * 0.2)` over `moved`; assert it against the bisection, and with `capped` true and a
  `scale` below it, that `scale` is returned.
- `latched_state_tests.rs`, `a_target_started_again_is_as_new_and_the_others_are_left`: assert first that target 1 differs from the new model
  (`before.w_target[1] > 0`, `before.beta[1] != fresh.beta[1]`), and at the end that `m.refit[0]` and `m.refit[2]` are as `before`.
- `latched_state_tests.rs`, `a_cadence_state_of_the_wrong_shape_or_numbers_is_unsound`: the comment says each number is finite, but `info` may be
  infinite, as the test itself asserts. Say so; add a non-finite `pen` and a NaN `info`.

## Entries that hold
- Equivalent, all three. At `r = 0`, `ln_1p(0)` is 0 and the next point is `d` itself; at `top <= 0` by rounding (`d <= 0`) both forms still
  return the same `d`. The third: `r = 0` and NaN have left the loop above.
- Tolerated: the tie at `|r| = 0.5`; and the rescue's three (`> to ==`, `> to <`, `- to +`): in about 440,000 rescues over 1.2 million draws, `alpha` and
  `wq` over nearly the whole range of the doubles, no rescue landed inside the bracket and no root or pass count differed.
- Every glm mutant of the batch's list is caught, listed, or (three, `Default::default()` of a type without one) does not build.

## At the merge (coordinator)
- The wave holds the tolerated list by module: the 11 entries go to `scripts/mutants_tolerated/rheon-core-glm.toml`, not to
  `scripts/mutants_tolerated.toml`, and TESTING.md's counts (1760; 524 in 508) must be counted again there.

## Kind 3
None. No test holds a behaviour that PLAN 973, 1016, 1024 or 1055 names as a fault.

## Fault of the library (not for the fixer)
- `negative_binomial_root` runs to its cap of 64 passes and keeps few digits of the move at `alpha` from about 1e290, because it forms `d / wq` first,
  which is subnormal there. Input: item 3's. The moves lost are below the rounding of `eta`, so only the time is lost. Not in PLAN.md: 1016
  names the identity and square-root links' steps, not this root under the log link. It could join 1016.

## Kind 6
One: the `info` comment above.

## Not done
No replacement above was compiled or run. The 263 caught mutants were not checked one by one; I read the list, not its logs.
