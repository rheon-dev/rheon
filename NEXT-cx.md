# Batch CX's second reading: what to correct

`REVIEW-cx.md` is the reading. Do every item marked must on this branch, as tests and list entries only (no library code), and the optional ones that take minutes.

Items: glm/guard_line_tests.rs's pass counts, which move with the platform's exp and ln (use 14, 10, 23, 13, 30), and `<=` for `assert_eq!(passes, PROX_PASSES)`; the wording of the `scaled_weight` and `prox_learn` entries.

lasso.rs's size failure in quick.sh is known and mended on the merged branch: run the steps after it by hand. Checks: the module's tests, tests/test_mutants_report.py, cargo fmt --check, clippy on rheon-core. Delete this file, the reading, and every working file at the root (BRIEF.md, caught-*, survivors-*, strip_tests.py). End with a commit titled "Done: CX corrections". Push at least every 30 minutes, to this branch only.
