# Batch BW closing checks, still running at 07:41 UTC (not for merging)

- `cargo fmt --check`: passed.
- `scripts/quick.sh --extended` (with `CARGO_BUILD_JOBS=1`, after the first run was killed for memory):
  static checks passed (1,007 tests); the Rust tests of the six crates it ran passed (11,621, none
  failed); the Python extension is building, the Python tests follow.
- `cargo clippy -D warnings`: one failure in untouched code, `bandit.rs:1493` (`manual_option_zip`);
  a run with that lint alone allowed follows the tests.

Deleted with `BRIEF.md` in "Done: BW review".
