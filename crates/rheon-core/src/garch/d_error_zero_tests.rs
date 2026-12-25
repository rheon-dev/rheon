//! FIGARCH's standard error of `d` where it would round to 0.

use super::*;

/// Beside `φ = β` (slopes of `β` a copy of `φ`'s) `d` keeps all its
/// information, and its error is `1/√(scale · h₂₂)`: at `h₂₂ = 10³⁰⁰` and a
/// scale of `10²⁰` the product leaves the doubles and the error rounds to 0.
/// A 0 claims `d` is known exactly, so it is read as no error at all.
#[test]
fn an_error_that_rounds_to_0_is_none() {
    let unit = [1.0, 1.0, 1e150, 1.0];
    let h: Vec<f64> = (0..16)
        .map(|e| {
            let (i, j) = (e / 4, e % 4);
            let c = f64::from(i == j || (i + j == 4 && i != 2));
            c * unit[i] * unit[j]
        })
        .collect();
    // At a scale that stays in the doubles it is the error above.
    let got = figarch_d_se(&h, 4.0);
    assert!((got / 5e-151 - 1.0).abs() < 1e-12, "{got:e}");
    assert!(
        figarch_d_se(&h, 1e20).is_infinite(),
        "{}",
        figarch_d_se(&h, 1e20)
    );
}
