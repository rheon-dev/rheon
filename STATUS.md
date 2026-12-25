# Status, 2026-12-25 02:20 UTC (deleted in the last commit)

All seven tasks are committed and pushed: 1031, 1037, 1034, 1035, 1036, 1032,
1038, each with its tests, and an EXCEPTION file for all but 1034. No code is
waiting to be pushed.

Running: `scripts/quick.sh --extended`'s steps, third start at 01:56 with two
build jobs. The first filled the disk and the second ran out of memory beside
clippy, both while building the Rust tests, so neither ran any. Now: static
checks 1006 passed; rheon-core's lib tests are running, one failure so far,
holt's pinned digest, which the merged holt work moves. Then rheon-polars and
the Python tests.

Passed: ruff, ruff format, mypy, cargo fmt, Sphinx -W. clippy (1.97) over the
workspace: four lints, all in files these tasks do not touch (bandit.rs,
bandit/choice_tests.rs, glm/negative_binomial_tests.rs, rcov/spot_tests.rs).
