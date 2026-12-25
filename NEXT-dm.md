# Batch DM's second reading: what to correct

`REVIEW-dm.md` is the reading. Do every item marked must on this branch, as tests and list entries only (no library code), and the optional ones that take minutes.

Items: the sizes stated in two reasons of mutants_tolerated/rheon-core-glm.toml: `prox_unit_deviance` (1.1e-12, not 1.3e-14) and `poisson_sqrt_root` column 44 (up to 50% of u, and a root against None at targets of a few least doubles).

lasso.rs's size failure in quick.sh is known and mended on the merged branch: run the steps after it by hand. Checks: the module's tests, tests/test_mutants_report.py, cargo fmt --check, clippy on rheon-core. Delete this file, the reading, and every working file at the root (BRIEF.md, caught-*, survivors-*, strip_tests.py). End with a commit titled "Done: DM corrections". Push at least every 30 minutes, to this branch only.
