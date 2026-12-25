# Review l: c632533d5..dc574a9c5 (corrchange, deco, gramfit and shard_merge, hawkes), read by git, nothing built

Paths are under `crates/rheon-core/src/`; line numbers are those of dc574a9c5. "Python port" means the crate's `two_prod`, `div_rn`
and `Expansion` rewritten in Python doubles beside exact fractions: the Rust itself was not run.

## Kind 1, production code
None. Every source file gains only `#[cfg(test)] mod` lines, but for `deco/level.rs`: a `#[cfg(test)]` call in `mean_u` and a
`#[cfg(test)] mod costs` that counts evaluations. Neither is in a build without tests, so no behaviour can move.

## Must: entries of mutants_equivalent.toml that are false
1. **`qp.rs`, `qp_solve`, `replace * with +`, `columns = [41, 65]`.** False at column 41. `design.a[p * n + p]` becomes
   `design.a[p + n + p]`; `a` has `n * n` entries, so with one slot the index is 1 of 1 and with two slots (p = 1) it is 4 of 4: a panic.
   One or two features with an intercept is an ordinary call. Change: `columns = [65]`, and in `gramfit/qp_value_tests.rs` add a solve
   of one slot with `Some(0)` as the intercept. Its answer by hand, not standardized: slope `cross_centred[i] / (comoments[i*k+i] + ridge)`,
   intercept `cross_moments[0] - means_by_target[i] * slope`.
2. **`shard_merge.rs`, `two_prod`, `replace || with &&`, `if !p.is_finite() || p == 0.0 {`.** False both ways (Python port).
   - Infinite `p`: the factors are scaled down first, so the split stays finite. `two_prod(1e160, 1e160)` is `(inf, 0)` and the mutant
     gives `(inf, 1.0798e304)`. The test's `1e200 * 1e200` (value_tests.rs:107) misses it because its scaled product overflows too.
   - `p` of 0: a rounded-up high half can carry a partial product to 5e-324. With `a = 0x1.3cab2e7a4405fp-537` and
     `b = 0x1.9de8b0f347f5dp-539` (2.7e-162 and 9.0e-163, legal values) the mutant gives `(0, 5e-324)`.
   Change: delete the entry; at value_tests.rs:107 add `assert_eq!(two_prod(1e160, 1e160), (f64::INFINITY, 0.0));`.
3. **`shard_merge/open.rs`, `div_rn`, `delete match arm 0`.** False where `q * den` is subnormal. There the next double down gives the same
   rounded product, so its remainder is 0 too, and the mutant returns that neighbour (`ra == 0`). Reachable: weights near 1e-100 and means
   near 1e-219; the port differed in all 40 of 40 such draws. Change: delete the entry; in `open_value_tests.rs` add
   `let (num, den) = (f64::from_bits(1 << 10), f64::from_bits((1023 - 332) << 52));` (2^-1064 and 2^-332) and
   `assert_eq!(div_rn(&expansion(&[num]), &[den], den), f64::from_bits((1023 - 732) << 52));` (2^-732, the exact quotient). In the port the
   original gives it and the mutant does not.

## Must: tests
4. **Kind 5, `deco_survivor_tests.rs:266-269`** ("A first block past the doubles"). `step` refuses a row holding 1e200 (`refused_step`,
   bound 1e100) before `advance_ratio`, so the pair is unchanged whatever that function does. The guard on infinite sums is never
   reached. Change: a second model, `let mut m = spread(1e-60); m.ratio.w2_share = 0.01;`, stepped with `[0.5e-60, 0.4e-60, -0.3, -0.7]`; assert
   `m.rho_w[2] > 0.0`; keep `(rho_w[2], rho[2])`; step `[1e100, -0.5e100, 0.3, 0.1]` (standardised near 1e160, so `s2` is infinite) and
   assert both are unchanged. Then step an ordinary row and assert `rho_w[2]` grew, which shows that the model was learning.
5. **Kind 4, `gramfit/shard_merge/value_tests.rs:16`**: exact equality with `2f64.powf(e as f64)`, down to 2^-1074, on the platform's `pow`.
   Change the expected value to one from exact arithmetic: start at 1.0 and double it, or halve it, `|e|` times.

## Kind 3 (a test that pins a wrong behaviour)
None.

## Faults in the crate, found while trying the entries (for the coordinator, not the test fixer; both by the Python port, not run)
- **A merge panics on legal large inputs.** `OpenEwCov::moments` forms `W * T` and `W * P` as doubles, about `W² x²`. Past 1.8e308 an
  infinity enters an `Expansion`, the next `add` makes a NaN, and `canonicalize` never empties its list and indexes past `MAX_PARTS + 1`.
  Two one-row shards of weight 1e55 with values 1e100 and -3e99 do it; so do weight 1e100 with 1e54. Weight 1e50 with 1e100 is fine.
  Both weights and values are legal up to 1e100. `merge_ewcovs`, and so the ridge, lasso and calibration merges, go through it.
- **`div_rn` can walk millions of doubles at tiny inputs.** Where the products are subnormal, `two_prod`'s error is off by a unit of
  5e-324, and the walk goes on until the product moves by one. At weight 8.200732722654155e-100 and mean 5.039511106624115e-217 the sign
  changes only after 8 to 17 million steps, for that one quotient. The two "loop" entries in mutants_tolerated.toml are about mutants, not this.
- `level_of` near a correlation of 1 (the "filed fault" entry): I recomputed `1 - ρ = 1.1738e-11`. It is filed already, as PLAN 1007.

## The 646 mutants of `OpenEwCov::moments`' return value
Yes, the tests must notice every one. cargo-mutants replaces the whole body by a constant tuple whose first entry, the weight, is 0, 1 or
-1. `a_merges_moments_are_those_of_all_the_rows` asserts `w == 31.0` on `moments()` itself (open_value_tests.rs:69), and nothing before
that line calls `moments`. So every such constant fails there, whatever its other four entries are. The sample of 20 was not needed.
This covers the replaced return value only, not the operator mutants inside the function.

## Optional
- `gramfit/shard_merge/value_tests.rs:872`: `got.n_eff() == total_w` compares an exact sum of three shard sums with one running sum. They
  need not round alike; it holds for seeds 44 and 45. Use `near`.
- `corrchange_survivor_tests.rs`, `the_scaled_fallback_has_no_value_for_a_constant_or_non_finite_column`: no non-finite column is tried.
  Add one of `f64::INFINITY`, or drop the words.
- `corrchange_survivor_tests.rs`, `a_remedys_bound_is_rounded_up_to_three_figures`: the comment says "never falls short", the assertion allows
  1e-11 short. Say so.
- `docs/TESTING.md`: check its count of entries at the merge. The list holds 702 equivalent and 173 tolerated at dc574a9c5, less the two
  deleted above.

## Kind 2 and the numbers recomputed
No expected value comes from the function it checks. `blend` and `spread_weight` repeat the documented plain form to pin its bits, beside
cases with values from outside. Recomputed, all right: both two-ulp quotients of `open_value_tests.rs` (exact fractions; each is 2 ulps
from the rounded quotient), four ties of `div_rn`, 1.125e308, the spread weight 1e-200, 2^-120, 2/3, the mean 8, 419,430 rows against 64 MiB,
`64 ε` at `1 - 2^-47`, 2/(4√3), the lag-0 variance 12.5, ⌊ln 200⌋ and ⌊ln 60⌋, 2^-1022 as a square, `scalarise`'s -1, 1/6, the hawkes counts
2, 4, 4, 18, 16/3 and 1, and the accumulator byte counts for 26, 25, 14, 11 and 4 accumulators.

## Kind 6
Two: the header of `shard_merge/value_tests.rs` names two of the file's many subjects; the "non_finite" test name above.

## Entries read
Every entry the range adds to both lists. All but the three above hold on the reading I could give them. Those that rest on a callee I
did not open: `EwCov` dropping the upper triangle on reading (`to_ewcov`, `* with /`). The measured sizes in mutants_tolerated.toml were not
measured again.

## Limits
All 13 added test files, `shard_merge/open.rs`, `gramfit/qp.rs` and `crit_table.rs` were read in full. Read in part: `shard_merge.rs` (not the
`serde_val` bridge, `merge_lassos`, `merge_ewclasses`, `merge_ddsketch_models`), `corrchange.rs`, `deco.rs`, `deco/level.rs`, `hawkes.rs`,
`merge.rs`, `cd.rs`, `lars.rs`, `exact.rs`. No replacement test above was compiled or run: confirm each fails under its mutant, and
item 4 in particular, whose values come from reading `deco.rs` only.
