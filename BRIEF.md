# Batch DQ: the second readings' corrections (tests and lists only, no library code)

Reset to this branch: your batch BT and all other read batches are merged in it. No mutant list
this time; make these changes, each checked by running the module's own tests.

**Must (your batch BT, `REVIEW-a-bt.md`):**
1. `scripts/mutants_equivalent/rheon-core-dist_fit.toml`: the five `standardized_after` entries
   (12 mutants) are not equivalent. Add the review's case as a test (expected values from the
   definition, computed at high precision, the source in a comment), show that it catches the
   eleven, delete those entries, and list the twelfth (`6.0 * ab * b`, column 20) as tolerated
   with its own reason, if no input you can construct shows it.
2. No reason may point to a comment elsewhere ("see above"): each stands alone.

**Optional, from the other readings; do those that hold up:**
3. `spec/bt_floor_tests.rs`: `holt` reads no features; give its case none.
4. `bank/unjudged_tests.rs`, `a_fit_with_no_readiness_under_a_column_prior_is_gated`: read
   `withheld_reason` too; the two `is_some()`: assert the fit's own prediction of the row.
5. `ensemble/late_tests.rs`, the comment on `run`: "`held` rows ... at half their weight's age" names
   nothing in the code.
6. glm's five binomial reasons in the equivalents: add that `most` cannot underflow at weights from
   1e-100 up. `glm/level_identified_tests.rs` `a_restored_levels_sums_are_checked`: break `xy`,
   `wy2` and `w2` too.
7. `fm/ct_tests.rs` `the_logistic_link...`: allow one subnormal step at `exp(-740)`.
   `holt/ct_read_tests.rs`: `Vec::with_capacity` promises at least the capacity; and the comment
   "clock 3 after 2, and 6 after 3" does not describe the read made.
8. hoeffding_tree_regressor's `attempt_tests.rs`: the counter `merged` counts failed attempts;
   `p` from scipy (a stated number) in place of the crate's `student_t_sf`. `accessor_tests.rs`
   `a_new_model_reports...`: write the number of bytes.

Then docs/TESTING.md's counts, `tests/test_mutants_report.py`, fmt and clippy on what you touched.
Delete this file and the review, and end with a commit titled "Done: DQ". Push at least every
30 minutes, to this branch only.
