//! The weight a stream settles at; moved out of `stream.rs` for its size.

/// The weight a stream settles at, read from where it stands: `weight`, the
/// accumulated weight before the next row (`weight_sum`'s meaning), less what
/// is left of the first row's, over the settled fraction:
///
/// ```text
/// weight_sum_settled = (W − w₁·(1 − s)) / s,    s = settled_frac
/// ```
///
/// On a regular stream -- rows `d` apart, each of weight `w` -- `W` after
/// `n` rows is `w·(1 − λⁿ)/(1 − λ)` and `s` is `1 − λⁿ⁻¹` (the first row
/// brings no clock), so this is `w/(1 − λ)`, the ceiling `1/(1 − λ^d)` in
/// rows (docs/WARMUP-AND-CONVERGENCE.md §5.1), exactly, from the second
/// row; on the first `s` is 0 and there is none (NaN). `w₁` is the first
/// row's weight, which on such a stream is every row's: the stream keeps no
/// first weight, so a caller hands the weight a row has there (docs/PLAN.md
/// task 198, D8).
///
/// Where `W − w₁(1 − s)` is 0 the stream has kept nothing but its first
/// row's weight -- a target present on that row alone -- and the computed
/// difference is the two terms' rounding, whose sign is the platform's
/// libm's: +5.7e-17 with `exp2` 1 ulp high, at or below 0 on Apple's, and a
/// positive one read as a ceiling of 5.7e-17 (task 273). So a difference
/// within that rounding is exactly 0. With `u = 2^-53`, `n = steps` the
/// decay steps `W` has been carried through (at least 1) and each libm
/// result within 2 ulp:
///
/// - `W`: each step multiplies by a factor within `2u` of its own and rounds
///   the product and the sum, `4u` of `W` a step, so at most `4u·n·W`. The
///   row weight `w₁` a caller hands is a mean of up to `n` weights, within
///   `u·n·w₁`.
/// - `1 − s`: `s = 1 − e` rounds once, by at most `u` since `s <= 1`, and
///   `e = 2^(−t/h)` carries `2u·e` from `exp2` and `ln 2·u·(t/h)·e <= 0.37u`
///   from the rounding of `t/h` (`x·2^−x <= 1/(e ln 2)`); `1 − s` is then
///   exact where `s >= 1/2` and rounds by `u` below. Within `4.4u` of the
///   exact `e` in all, absolutely: when `s` is near 1, a part of `1 − s` many
///   times `u` (`2.7e-15` of it at 98% settled). `λ^t` from `powf` is bounded
///   the same way.
/// - The product `w₁·(1 − s)` and the difference round by `u` of their
///   operands.
///
/// That is at most `(4n + 2)·u·W + (n + 6.4)·u·w₁ <= 8u·n·(W + w₁)`. A real
/// ceiling `C` comes in far above it: on a regular stream the difference is
/// `s·C` and `W + w₁ <= C + 2w₁ <= 3C`, so the band takes it only where `s
/// <= 24u·n`, which needs rows closer than `2^-47` of a half-life.
pub fn settled_weight(weight: f64, first: f64, settled: f64, steps: f64) -> f64 {
    if !(settled > 0.0 && settled.is_finite()) {
        return f64::NAN;
    }
    let rest = weight - first * (1.0 - settled);
    let noise = 8.0 * (f64::EPSILON / 2.0) * steps.max(1.0) * (weight.abs() + first.abs());
    if rest.abs() <= noise {
        0.0
    } else {
        rest / settled
    }
}
