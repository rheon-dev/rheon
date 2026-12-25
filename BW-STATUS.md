# Batch BW closing checks, only clippy left, 09:03 UTC (not for merging)

- `cargo fmt --check`: passed.
- Rust tests (`quick.sh --extended`, six crates): 11,621 passed, none failed.
- Python tests: 27,420 passed, 28 skipped, 2 failed, and the 52 serial ones passed. Neither failure is
  from this batch (the branch differs from d30a97328 only in `#[cfg(test)]` Rust and these notes):
  - `tests/test_cpu_paths.py`: `leaf_linear::` is not in the workflow's `SDE_TESTS`.
  - `tests/test_golden_pipeline.py`: `holt.pred_y0@25` is -0.4518, the pin -0.6510.
- clippy: running.

Deleted with `BRIEF.md` in "Done: BW review".
