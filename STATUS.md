# Status, 2026-12-25 01:50 UTC (deleted in the last commit)

All seven tasks are committed and pushed: 1031, 1037, 1034, 1035, 1036, 1032,
1038, each with its tests, and an EXCEPTION file for all but 1034. No code is
waiting to be pushed.

Running: `scripts/quick.sh --extended`'s steps on 528e6431a. The first run
filled the disk while linking the Rust tests and counts for nothing but its
static checks; it was started again from a clean `target/test-opt` at 01:27.
So far: static checks 1006 passed; the Rust tests are compiling.

Passed: ruff, ruff format, mypy, cargo fmt, Sphinx -W.
Not run yet on these commits: clippy, the full Rust and Python tests.
