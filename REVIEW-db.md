# Review DB: multinomial.rs, d538fbbd1 against 66973c027

Production code: only three `#[cfg(test)] mod ...;` lines. Nothing can move.

- must: multinomial/restore_tests.rs:171, `the_edges_of_the_ranges_are_taken`, `m.start.decay_tried = f64::INFINITY`: pinned as a stream's value, and no stream writes it. `Start::renormalize` clamps it with `.min(f64::MAX)`. Use `f64::MAX`; no listed mutant needs the infinity. `check_restored` accepting an infinite `decay_tried`, `decay_mid` or row decay is laxity in the crate, not a rule to hold.
- must (merge): BRIEF.md, caught-db.txt, survivors-db.txt and strip_tests.py are still on the branch. Remove them.
- optional, a question on the crate, not pinned by the test: settings_tests.rs:72 `a_step_that_is_not_finite_is_undone_and_counted` checks `params` and the count. `step_fit` sets `self.pull = 0.0` (multinomial.rs:1301) before the step and does not restore it when the step is undone, while the failed factor's branch keeps it ("the prior's pull keeps the decay since the last step that was taken"). So an undone step loses the decay its prior gradient still owes. Read from the source; no stream reaching it was built.
- optional: same test, "the fit left as it stood before the row": the coefficients are; `info` has learned the row. Say "the coefficients".
- optional: mutants_equivalent, `default_max_se -> 1.0`: true today (`DEFAULT_GLM_MAX_SE` is 1.0), but the entry would still match, falsely, if that constant changed. A test that the default equals the constant does not help; say in the reason that it holds while the constant is 1.0.
- optional: restore_tests.rs repeats 5 damages of tests.rs `a_state_round_trips_and_a_damaged_one_is_refused` and the frozen shape, room and committed-start checks of mutant_tests.rs `a_restored_start_is_held_to_its_shape_and_its_room`.

Recomputed: s_cut (3), prior rows and ridge (6), top-up (3), buffer weights (2) and bytes (2), unit, target weight 120, the information's cap (26,264 bytes, past the start's 4,992), the start's need (42 rows, 7,728 bytes, past the fixed 2,856). The 17 changes in `models_are_equal_where_their_state_is` are the 17 fields `eq` reads.

Fragility: exact equalities are on sums of halves and on powers of two, without `ln` or `exp`. Whether `started()` holds after 700 and 3000 rows was not recomputed.

## Merging DA, DH and DB (the same section in all three files)

- must: `git merge-tree` conflicts, each pair, in docs/TESTING.md (the counts) and scripts/mutants_equivalent/rheon-core-multinomial.toml (all append at the end: keep every entry, 4 + 1 + 1). DA and DH also conflict at the end of multinomial/fit.rs: keep both module lines. DA and DB conflict in BRIEF.md; DH and DB in the two tobit lists, which comes from their bases, not from these batches.
- must: recount docs/TESTING.md from the merged lists (`test_testing_md_counts_the_lists_it_describes`). These batches add 6 equivalent entries, and 1 tolerated once DA's three are removed.
