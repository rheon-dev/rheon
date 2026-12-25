# Batch BW closing checks, still running at 08:39 UTC (not for merging)

- `cargo fmt --check`: passed.
- `scripts/quick.sh --extended` (with `CARGO_BUILD_JOBS=1`, after the first run was killed for memory):
  static checks passed (1,007 tests); the Rust tests of the six crates it ran passed (11,621, none
  failed). The run was then stopped at the session's two-hour background limit while building the
  Python extension.
- The extension, rebuilt on its own, built; the Python tests (`not soak and not oracle_grid`, static
  checks left out as already run) are 68% through with one failure, its name not yet printed.
- `cargo clippy -D warnings`: one failure in untouched code, `bandit.rs:1493` (`manual_option_zip`);
  a run with that lint alone allowed follows the Python tests.

Deleted with `BRIEF.md` in "Done: BW review".
