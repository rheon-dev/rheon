# Batch EC closing checks, still running at 15:25 UTC (not for merging)

- `cargo fmt --check`: passed.
- `scripts/quick.sh --extended`: stopped at its static checks (1,007 passed, 1 failed), before the
  Rust and Python tests. The failure is from the merged branch, not this batch (no change here to
  `budgets.toml`): `tests/test_budgets.py`, `instructions.quantile: 14431956 -> 17903506 with no
  [[raised]] entry`, reported at 4e5c15d99.
- The Rust tests of its six crates are running on their own (built; 21 suites and 150 tests passed, none failed, rheon-core's own running); then the extension and the Python tests,
  then clippy.

Deleted with `BRIEF.md` in "Done: EC".
