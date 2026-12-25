# Batch DI's second reading: what to correct

`REVIEW-di.md` is the reading. Do every item marked must on this branch, as tests and list entries only (no library code), and the optional ones that take minutes.

The must: the two `replay` entries of `mutants_equivalent/rheon-core-multinomial.toml` (`&&` to `||`, `||` to `&&`). A direct unit test of `replay` catches both: `v = [1e200]`, whose `phi` is infinite, and a `rec` of another length. Write it, see it fail with each mutant made by hand, and delete both entries.

Set docs/TESTING.md's counts from the lists (tests/test_mutants_report.py checks them). lasso.rs's size failure in quick.sh is known and mended on the merged branch: run the steps after it by hand.

Checks: the module's tests, tests/test_mutants_report.py, cargo fmt --check, clippy on rheon-core. Delete this file, the reading, and any working file left at the root. End with a commit titled "Done: DI corrections". Push at least every 30 minutes, to this branch only.
