# DD: refs/vm/survivors-z2 274da56cc, base c903ca8bb

Read whole: the diff of crates, scripts and docs. Nothing built or run.

- kalman.rs:3229, 3979 and 5509: production change is two `#[cfg(test)]` counter statements and one `#[cfg(test)] thread_local!` (`SIZING_LOOPS`, `TAKE_ROW_LANES`); smooth.rs gains a `#[cfg(test)] mod`. All compile out of a release build. No change needed.
- kalman/dd_tests.rs:81, 121, 126, 189, `an_intercept_sized_alone_...`, `per_slot_half_lives_...`, `a_shared_finite_half_life_...`: `assert_eq!` to the bit between the platform's `f64::exp2` and the crate's `libm::exp2`. At 0.05, 0.025 and 0.15 Apple's exp2 gives the correctly rounded double, so arm64 macOS should pass; ucrt was not measured. Expect `libm::exp2(...)` in the tests. must
- BRIEF.md, caught-dd.txt, survivors-dd.txt, strip_tests.py at the root: "not for merging" by the brief, still in the branch. Delete. must
- scripts/mutants_equivalent/rheon-core-kalman.toml:130, `prior_quad`, `g[i] * za[0] + scale[i] * za[i]`, `* -> /`: the reason holds for column 34 only, but with no `columns` the entry also excuses column 53, which it calls caught. Add `columns = [34]`. must
- kalman/dd_tests.rs:354, `the_prior_quadratic_form_is_of_the_covariance_the_step_ages_to`: the oracle ages by `age_state`, which shares `discount_factors_with_f` with `prior_quad`: it holds the two readings to each other, not the factors. The factors have tests of their own. optional
- kalman/dd_tests.rs:493, `the_symmetric_product_is_each_rows_sum_from_the_left`: under 8 slots the tolerance is 1e-12, where `matvec` also sums from 0 in order: compare exactly. optional
- kalman/smooth/dd_tests.rs:59, `a_reversion_per_slot_is_checked_for_a_repair`: asserts only `> 0` for a count that is known. optional
- The other 7 equivalent entries and the longer reason on `if coupled && i > 0` are derived and true. The tolerated one (`v_idx *= 4`) is true: the index stays 0 and the loop is endless from 4 full vectors on. "four lanes' tiles" should read "four vectors". optional
- The last commit says the closing checks are still running; no result is recorded.

## Merging (DC, DD, and survivors-x at 716d663ac)

- No counter is added twice. DC: `DIAGONAL_READS`, `ONE_COVARIANCE_MARKS`, `VECTOR_MAPS`. DD: `SIZING_LOOPS`, `TAKE_ROW_LANES`. x: `TILED_PRODUCTS`.
- `git merge-tree`: all three pairs conflict in docs/TESTING.md (the counts) and scripts/mutants_equivalent/rheon-core-kalman.toml (entries appended at the same end): keep all entries.
- kalman.rs conflicts only between DD and x, just before `mod load_shape_tests`: DD's `thread_local!` and `mod dd_tests` against x's six `mod dj_*`. Keep both, and see that each item keeps its own `#[cfg(test)]`, which git shares across the marker. DC merges clean with either.
- DD and x also conflict in BRIEF.md, which neither should carry.
- Counts once all three are in, at these SHAs: 2386 equivalent entries; 860 tolerated in 823 entries (survivors-f's base already adds one of `Rls`).
- DC and DD both test the discount's fast path; DD's `the_symmetric_product_...` and x's dj_matvec_tests.rs both test `matvec_sym`. No name clashes.
- docs/TESTING.md, the tolerated count: survivors-f and survivors-z2 both read "854, in 818 entries" for different entries, so git merges them silently to a wrong number. DC and DD together: 2379 equivalent, 855 tolerated in 819. must (at the merge)
