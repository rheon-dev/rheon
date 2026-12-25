# Status, 2026-12-25 03:02 UTC (deleted in the last commit)

All seven tasks are committed and pushed: 1031, 1037, 1034, 1035, 1036, 1032,
1038, each with its tests, and an EXCEPTION file for all but 1034. No code is
waiting to be pushed.

The closing run (`scripts/quick.sh --extended`'s steps, from 01:56):
- static checks: 1006 passed.
- cargo test of rheon-core and rheon-polars, extended tests included: every
  failure is one known before these tasks. In rheon-core: holt's pinned
  digest, holt_golden, four state_fixtures tests (holt's files) and sgt's
  a_bin_without_hessians_holds_the_moments_of_one_that_has_them; its lib tests
  5764 passed, 2 failed. In rheon-polars: three state_fixtures tests.
- pytest: at 75%, no failure so far.

Next task, 1055, is under way in a worktree of its own and comes as one
commit. Reproduced through the bank, and two more of its kind found: a
clocked calibration whose residuals cancel within one stamp (0.1, 0.1, 0.1,
-0.3) saves a long-run variance of -2.8e-17, which a load refuses; and a run
of predictions near 5e153 takes the metrics' squared error past the doubles.

Passed: ruff, ruff format, mypy, cargo fmt, Sphinx -W. clippy (1.97) over the
workspace: four lints, all in files these tasks do not touch (bandit.rs,
bandit/choice_tests.rs, glm/negative_binomial_tests.rs, rcov/spot_tests.rs).
