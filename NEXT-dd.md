# Batch DD's second reading: what to correct

`REVIEW-dd.md` is the reading. Do every item marked must on this branch, as tests and list entries only (no library code), and the optional ones that take minutes.

Items: `libm::exp2` as the expected value in dd_tests.rs, `columns = [34]` on prior_quad's entry, the working files.

For each entry the reading calls false: write the test it gives, see it fail with the mutant made by hand, and delete the entry. Set docs/TESTING.md's counts from the lists (tests/test_mutants_report.py checks them). lasso.rs's size failure in quick.sh is known and mended on the merged branch: run the steps after it by hand.

Checks: the module's tests, tests/test_mutants_report.py, cargo fmt --check, clippy on rheon-core. Delete this file, the reading, and every working file at the root (BRIEF.md, SURVIVORS.md, caught-*, survivors-*, strip_tests.py). End with a commit titled "Done: DD corrections". Push at least every 30 minutes, to this branch only.
