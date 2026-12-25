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
