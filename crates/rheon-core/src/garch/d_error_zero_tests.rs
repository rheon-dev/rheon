//! FIGARCH's standard error of `d` at the ends of the doubles.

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

/// The directions are taken largest pivot first whatever `ω`'s unit. `β` is
/// `ω`'s copy but for `2·10⁻¹⁰`, over the floor, and keeps `0.56·10⁻¹⁰`
/// beside `φ`, under it: `β` is left out, and `d`, which `ω` and `φ` tell
/// nothing of, keeps an error of 1. At `ω`'s information of `1.1·10¹⁶⁰` its
/// square leaves the doubles and its scaled entry rounds to over 1, so `ω`
/// is the first direction taken.
#[test]
fn the_order_of_the_directions_does_not_hang_on_omegas_unit() {
    for w in [1.0, 1.1e160_f64] {
        let mut h = [0.0; 16];
        (0..4).for_each(|i| h[i * 5] = 1.0);
        h[0] = w;
        let r = (1.0 - 2e-10_f64).sqrt() * w.sqrt();
        for (i, j, v) in [(0, 3, r), (1, 3, 1.2e-5), (2, 3, 6e-6)] {
            (h[i * 4 + j], h[j * 4 + i]) = (v, v);
        }
        assert_eq!(unit_diagonal(&h, 4, 4).unwrap()[0] > 1.0, w > 1.0);
        let got = figarch_d_se(&h, 1.0);
        assert!((got - 1.0).abs() < 1e-9, "{w:e}: {got}");
    }
}
