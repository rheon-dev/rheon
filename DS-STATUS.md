# Batch DS closing checks, still running at 12:43 UTC (not for merging)

- `cargo fmt --check`: passed.
- `scripts/quick.sh --extended` (`CARGO_BUILD_JOBS=2`): static checks passed (1,008 tests); the Rust
  test binaries are building.
- clippy: after the tests.

Deleted with `BRIEF.md` in "Done: DS".
