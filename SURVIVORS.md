# Survivors left open (batch DP)

## `family.rs` 755:41, `y > 0.0` → `y >= 0.0`, in `Family::unit_deviance_with`

Not equivalent, so it is not listed. The two part only at `y = 0` with a
mean so small that `μ^(1−p)` passes the doubles, and there the mutant gives
the definition's value and the crate does not:

    Tweedie, p = 1.99, y = 0, mu = 1e-320
    crate:  +inf
    mutant: 2 mu^(2-p) / (2-p), about 0.126

The crate reaches `at_once = +inf` from the NaN of `0 · ∞` and returns it,
because `y > 0.0` is false. A test of that value fails on the crate as it is.
It is caught by a test of that value once the fault is fixed.

## Final checks on 39a68b193 (in progress)

- `cargo fmt --check`: passes.
- `cargo clippy --workspace --all-targets -- -D warnings`: fails on lints in
  files this session did not write (`bandit.rs:1493`, and test files under
  `bandit/`, `dynamic_factor/`, `fm/`, `glm/` and `qp_`).
- `quick.sh --extended`: stops at its static checks on one failure,
  `lasso.rs` at 260,809 bytes (cap 260,000), the size it has in the batch's
  brief commit. The Rust and Python tests it plans are being run by hand.
- At 12:21 UTC: 4,546 `rheon-core` tests (extended included) had passed with
  no failure, and the rest were running.
