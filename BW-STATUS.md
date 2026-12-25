# Batch BW closing checks, still running at 07:12 UTC (not for merging)

- `cargo fmt --check`: passed.
- `scripts/quick.sh --extended` (with `CARGO_BUILD_JOBS=1`, after the first run was killed for memory):
  static checks passed (1,007 tests); the Rust test binaries built; the first 21 test results are ok
  and `rheon-core`'s lib tests (with the extended ones) are running. The other crates, the extension
  and the Python tests follow.
- `cargo clippy -D warnings`: one failure in untouched code, `bandit.rs:1493` (`manual_option_zip`);
  a run with that lint alone allowed follows the tests.

Deleted with `BRIEF.md` in "Done: BW review".
